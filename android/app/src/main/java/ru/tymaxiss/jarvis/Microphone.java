package ru.tymaxiss.jarvis;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.os.Process;

/** Each capture belongs to precisely one listen request. No files or background service. */
final class Microphone {
    interface Listener {
        void level(Microphone source, float rms);
        void failed(Microphone source);
    }

    private static final int RATE = 16000;
    private static final int CHANNEL = AudioFormat.CHANNEL_IN_MONO;
    private static final int FORMAT = AudioFormat.ENCODING_PCM_16BIT;
    private final Listener listener;
    private final Link link;
    private final int turn;
    private volatile boolean stopped;
    private AudioRecord active;

    Microphone(Link link, int turn, Listener listener) {
        this.link = link;
        this.turn = turn;
        this.listener = listener;
    }

    void start() {
        new Thread(this::stream, "jarvis-mic").start();
    }

    synchronized void close() {
        stopped = true;
        if (active != null) {
            try {
                active.stop();
            } catch (IllegalStateException ignored) {}
        }
    }

    private static AcousticEchoCanceler echo(int session) {
        AcousticEchoCanceler effect = null;
        try {
            if (AcousticEchoCanceler.isAvailable()) {
                effect = AcousticEchoCanceler.create(session);
                if (effect != null) effect.setEnabled(true);
            }
        } catch (RuntimeException ignored) {
            // Some devices provide their own processing for VOICE_COMMUNICATION.
        }
        return effect;
    }

    @SuppressLint("MissingPermission") // MainActivity checks immediately before starting. Handle revocation below.
    private void stream() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO);
        AudioRecord audio = null;
        AcousticEchoCanceler effect = null;
        try {
            if (stopped) return;
            int minimum = AudioRecord.getMinBufferSize(RATE, CHANNEL, FORMAT);
            if (minimum <= 0) throw new IllegalStateException();
            audio = new AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, RATE, CHANNEL,
                    FORMAT, Math.max(minimum * 2, Frames.SAMPLES * 8));
            effect = echo(audio.getAudioSessionId());
            synchronized (this) {
                if (stopped) return;
                audio.startRecording();
                if (audio.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                    throw new IllegalStateException();
                }
                active = audio;
            }
            short[] samples = new short[Frames.SAMPLES];
            int offset = 0;
            int count = 0;
            while (!stopped) {
                int read = audio.read(samples, offset, samples.length - offset);
                if (stopped) return;
                if (read <= 0) throw new IllegalStateException();
                offset += read;
                if (offset != samples.length) continue;
                offset = 0;
                link.audio(turn, samples);
                if ((count++ & 1) == 0) {
                    double power = 0;
                    for (short sample : samples) power += (double) sample * sample;
                    listener.level(this, Math.min(1f, (float) Math.sqrt(power / samples.length) / 5000f));
                }
            }
        } catch (RuntimeException e) {
            if (!stopped) listener.failed(this);
        } finally {
            synchronized (this) { active = null; }
            if (effect != null) effect.release();
            if (audio != null) audio.release();
        }
    }
}
