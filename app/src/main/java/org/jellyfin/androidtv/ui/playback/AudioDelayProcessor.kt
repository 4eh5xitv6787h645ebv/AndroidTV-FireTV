package org.jellyfin.androidtv.ui.playback

import androidx.annotation.OptIn
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor.AudioFormat
import androidx.media3.common.audio.BaseAudioProcessor
import androidx.media3.common.util.UnstableApi
import timber.log.Timber
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import kotlin.math.min

/**
 * An AudioProcessor that delays audio samples by a configurable amount.
 *
 * Positive delay values will delay the audio (make it play later),
 * which effectively makes video appear ahead of audio.
 *
 * Negative delay values will advance the audio (skip initial samples),
 * which effectively makes audio appear ahead of video.
 *
 * Why we extend BaseAudioProcessor + override isActive():
 *
 * When delay == 0 we want this processor fully excluded from the active
 * audio-processing chain. Having even an "inactive-but-present" processor in
 * the chain breaks ExoPlayer's ability to drop frames and resync video after
 * an HDMI/HDR/DV handshake surface blackout on Android TV (Shield).
 *
 * BaseAudioProcessor gives us proper buffer management (replaceOutputBuffer),
 * but its default isActive() is derived from pendingOutputAudioFormat which is
 * only set during configure() — meaning if we returned NOT_SET from onConfigure
 * for delay=0, we'd never be able to become active later without a format
 * change. So we always return a valid format from onConfigure and override
 * isActive() with our own state. AudioProcessingPipeline.flush() re-evaluates
 * isActive() on every flush and rebuilds its active processor list, so a
 * delay change triggered by setAudioDelay()→seekTo()→flush will correctly
 * add or remove us from the active chain.
 */
@OptIn(UnstableApi::class)
class AudioDelayProcessor : BaseAudioProcessor() {

    private companion object {
        // Upper bound on pooled input buffers. At 2s max delay and typical 20ms
        // input chunks that's ~100 live buffers at steady state; 256 leaves headroom
        // without indefinitely retaining direct memory if the input chunk size shrinks.
        const val POOL_CAP = 256
    }

    @Volatile
    private var pendingDelayMs: Long = 0
    private var delayMs: Long = 0

    private var delayBytes: Int = 0          // positive delay: bytes to buffer
    private var skipBytesRemaining: Int = 0  // negative delay: bytes still to skip

    private val delayBuffer: ArrayDeque<ByteBuffer> = ArrayDeque()
    private var bufferedBytes: Int = 0

    // Pool of reusable direct buffers. Populated on poll from delayBuffer when a
    // buffer is fully drained, avoiding per-input allocateDirect calls during
    // steady-state delayed playback.
    private val bufferPool: ArrayDeque<ByteBuffer> = ArrayDeque()

    fun setDelayMs(delayMs: Long) {
        Timber.d("AudioDelayProcessor: Setting delay to %d ms", delayMs)
        this.pendingDelayMs = delayMs
    }

    fun getDelayMs(): Long = delayMs

    override fun onConfigure(inputAudioFormat: AudioFormat): AudioFormat {
        Timber.d("AudioDelayProcessor: configure called with format: %s", inputAudioFormat)

        if (inputAudioFormat.encoding == C.ENCODING_INVALID) {
            return AudioFormat.NOT_SET
        }

        // Always return a valid output format so BaseAudioProcessor's internal
        // state is set up correctly. Our override of isActive() determines
        // whether the pipeline actually uses us.
        applyPendingDelay(inputAudioFormat)
        return inputAudioFormat
    }

    override fun isActive(): Boolean = delayMs != 0L

    private fun applyPendingDelay(fmt: AudioFormat) {
        delayMs = pendingDelayMs

        if (delayMs == 0L) {
            delayBytes = 0
            skipBytesRemaining = 0
            return
        }

        // Compute frames first, then multiply by frame size, so the result is always
        // frame-aligned. A naïve bytesPerMs truncation (e.g. 44100Hz 5.1 gives 529
        // bytes/ms which is not a multiple of the 12-byte frame) would produce
        // partial-frame emits and corrupt channel ordering.
        val frameSize = getBytesPerSample(fmt.encoding) * fmt.channelCount
        val absDelayMs = if (delayMs > 0) delayMs else -delayMs
        val frames = (absDelayMs * fmt.sampleRate.toLong()) / 1000L
        val bytes = (frames * frameSize).toInt()

        if (delayMs > 0) {
            delayBytes = bytes
            skipBytesRemaining = 0
            Timber.d("AudioDelayProcessor: Delay = %d bytes", delayBytes)
        } else {
            skipBytesRemaining = bytes
            delayBytes = 0
            Timber.d("AudioDelayProcessor: Skip = %d bytes", skipBytesRemaining)
        }
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        if (!inputBuffer.hasRemaining()) return

        // Negative delay: drop initial samples
        if (skipBytesRemaining > 0) {
            val toSkip = min(skipBytesRemaining, inputBuffer.remaining())
            inputBuffer.position(inputBuffer.position() + toSkip)
            skipBytesRemaining -= toSkip
            if (!inputBuffer.hasRemaining()) return
        }

        if (delayBytes > 0) {
            // Positive delay: buffer input, emit what exceeds the delay window
            val copy = acquireBuffer(inputBuffer.remaining())
            copy.put(inputBuffer)
            copy.flip()
            bufferedBytes += copy.remaining()
            delayBuffer.offer(copy)

            if (bufferedBytes > delayBytes) {
                emitFromDelayBuffer(bufferedBytes - delayBytes)
            }
        } else {
            // No positive delay in effect (e.g. negative-delay skip already completed, or delay==0
            // but we're still in the active chain momentarily). Pass through.
            val output = replaceOutputBuffer(inputBuffer.remaining())
            output.put(inputBuffer)
            output.flip()
        }
    }

    private fun emitFromDelayBuffer(bytesToEmit: Int) {
        val output = replaceOutputBuffer(bytesToEmit)
        var remaining = bytesToEmit
        while (remaining > 0) {
            val buf = delayBuffer.peek() ?: break
            val toRead = min(remaining, buf.remaining())
            val oldLimit = buf.limit()
            buf.limit(buf.position() + toRead)
            output.put(buf)
            buf.limit(oldLimit)
            remaining -= toRead
            bufferedBytes -= toRead
            if (!buf.hasRemaining()) {
                delayBuffer.poll()
                recycleBuffer(buf)
            }
        }
        output.flip()
    }

    private fun acquireBuffer(minSize: Int): ByteBuffer {
        while (bufferPool.isNotEmpty()) {
            val buf = bufferPool.pollFirst()
            if (buf.capacity() >= minSize) {
                buf.clear()
                return buf
            }
            // Too small — drop it and let the next candidate (or fresh alloc) serve.
        }
        return ByteBuffer.allocateDirect(minSize).order(ByteOrder.nativeOrder())
    }

    private fun recycleBuffer(buf: ByteBuffer) {
        // Bound the pool so we don't retain buffers indefinitely after the delay
        // shrinks. Cap is generous relative to typical input chunk counts at max delay.
        if (bufferPool.size < POOL_CAP) bufferPool.offerFirst(buf)
    }

    override fun onQueueEndOfStream() {
        if (bufferedBytes > 0) {
            emitFromDelayBuffer(bufferedBytes)
        }
    }

    override fun onFlush() {
        // Return any in-flight buffers to the pool instead of dropping them on the floor.
        while (delayBuffer.isNotEmpty()) recycleBuffer(delayBuffer.poll())
        bufferedBytes = 0
        // Re-apply pending delay so the next isActive() check picks up user changes.
        // AudioProcessingPipeline.flush() calls isActive() after our flush() and
        // rebuilds its active processor list, so this is how a delay change made
        // via setAudioDelay()→seekTo() takes effect mid-playback.
        if (inputAudioFormat != AudioFormat.NOT_SET) {
            applyPendingDelay(inputAudioFormat)
        }
    }

    override fun onReset() {
        // Intentionally do NOT clear pendingDelayMs: it is a user-configured setting
        // that should survive a sink tear-down and be re-applied on next onConfigure.
        delayMs = 0
        delayBytes = 0
        skipBytesRemaining = 0
        delayBuffer.clear()
        bufferPool.clear()
        bufferedBytes = 0
    }

    private fun getBytesPerSample(encoding: Int): Int = when (encoding) {
        C.ENCODING_PCM_8BIT -> 1
        C.ENCODING_PCM_16BIT, C.ENCODING_PCM_16BIT_BIG_ENDIAN -> 2
        C.ENCODING_PCM_24BIT, C.ENCODING_PCM_24BIT_BIG_ENDIAN -> 3
        C.ENCODING_PCM_32BIT, C.ENCODING_PCM_32BIT_BIG_ENDIAN -> 4
        C.ENCODING_PCM_FLOAT -> 4
        else -> 2
    }
}
