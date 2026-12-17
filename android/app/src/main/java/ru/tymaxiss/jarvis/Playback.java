package ru.tymaxiss.jarvis;

import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioTrack;
import android.os.SystemClock;

import com.k2fsa.sherpa.onnx.GeneratedAudio;

/** One reply. Piper can prepare the next sentence while the current one plays. */
final class Playback implements AutoCloseable {
    private volatile boolean cancelled;
    private AudioTrack current;
    private int frames;
    private long deadline;

    boolean cancelled() { return cancelled; }

    // Called on the UI thread, including while the worker is in native inference.
    synchronized void cancel() {
        cancelled = true;
        if (current != null) {
            try {
                current.pause();
            } catch (IllegalStateException ignored) {
                // A disconnected audio device can invalidate the track before release.
            }
        }
    }

    void play(GeneratedAudio audio) {
        play(audio, 1f);
    }

    void play(GeneratedAudio audio, float volume) {
        float[] samples = audio.getSamples();
        if (cancelled) return;
        if (volume != 1f) {
            for (int i = 0; i < samples.length; i++) {
                samples[i] = Math.max(-1f, Math.min(1f, samples[i] * volume));
            }
        }
        if (samples.length == 0) throw new IllegalStateException("Empty Piper output");
        int rate = audio.getSampleRate();
        AudioTrack next = new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setSampleRate(rate).build())
                .setTransferMode(AudioTrack.MODE_STATIC)
                .setBufferSizeInBytes(samples.length * Float.BYTES)
                .build();
        try {
            if (next.write(samples, 0, samples.length, AudioTrack.WRITE_BLOCKING) != samples.length) {
                throw new IllegalStateException("Incomplete audio buffer");
            }
            awaitEnd();
            synchronized (this) {
                if (cancelled) return;
                next.play();
                current = next;
                frames = samples.length;
                deadline = SystemClock.elapsedRealtime() + 5000 + frames * 1000L / rate;
            }
        } finally {
            if (current != next) next.release();
        }
    }

    void awaitEnd() {
        if (current == null) return;
        while (!cancelled && current.getPlaybackHeadPosition() < frames) {
            if (SystemClock.elapsedRealtime() > deadline) throw new IllegalStateException("Audio output stalled");
            SystemClock.sleep(15);
        }
        close();
    }

    @Override public synchronized void close() {
        if (current != null) {
            current.release();
            current = null;
        }
    }
}
