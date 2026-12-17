package ru.tymaxiss.jarvis;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import org.json.JSONObject;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** UI-owned queue. Only the worker touches Piper, even across Activity recreation. */
final class Speech {
    private static final ExecutorService worker = Executors.newSingleThreadExecutor(
            job -> new Thread(job, "jarvis-speech"));
    private final Context app;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable changed;
    private record Job(RemoteVoice remote, Runnable done) {}
    private final Map<Playback, Job> playing = new LinkedHashMap<>();
    private Piper piper;
    private int notice;
    private boolean closed;

    Speech(Context context, Runnable changed) {
        app = context.getApplicationContext();
        this.changed = changed;
    }

    boolean available() { return notice != R.string.offline_voice; }
    int notice() { return notice; }
    boolean speaking() { return !playing.isEmpty(); }

    void say(String text, Runnable done) {
        say(text, 1f, 1f, null, done);
    }

    void say(String text, float speed, float volume, RemoteVoice remote, Runnable done) {
        if (closed || text.isEmpty()) {
            done.run();
            return;
        }
        notice = 0;
        Playback reply = new Playback();
        playing.put(reply, new Job(remote, done));
        worker.execute(() -> speak(reply, text, speed, volume, remote));
    }

    void audio(JSONObject packet) {
        for (Job job : playing.values()) {
            if (job.remote() != null) job.remote().receive(packet);
        }
    }

    private void speak(Playback reply, String text, float speed, float volume, RemoteVoice remote) {
        int message = 0;
        try (reply) {
            if (reply.cancelled()) return;
            if (remote != null) {
                text = remote.play(reply, volume);
                if (!text.isEmpty()) {
                    message = R.string.fallback_voice;
                    ui.post(() -> {
                        if (playing.containsKey(reply)) {
                            notice = R.string.fallback_voice;
                            changed.run();
                        }
                    });
                }
            }
            for (String part : SpeechText.split(text)) {
                if (reply.cancelled()) return;
                if (piper == null) piper = new Piper(app);
                if (reply.cancelled()) return;
                reply.play(piper.generate(part, speed), volume);
            }
            reply.awaitEnd();
        } catch (IOException | RuntimeException | LinkageError ignored) {
            // Text stays available on devices with a missing native library or broken audio output.
            message = R.string.offline_voice;
        } finally {
            int result = message;
            ui.post(() -> finish(reply, result));
        }
    }

    private void finish(Playback reply, int result) {
        Job job = playing.remove(reply);
        if (job == null) return; // stop() already acknowledged this reply.
        notice = result;
        job.done().run();
        changed.run();
    }

    void stop() {
        for (Map.Entry<Playback, Job> item : playing.entrySet()) {
            item.getKey().cancel();
            RemoteVoice remote = item.getValue().remote();
            if (remote != null) remote.cancel();
        }
        for (Job job : playing.values()) job.done().run();
        playing.clear();
        notice = 0;
    }

    void close() {
        closed = true;
        stop();
        worker.execute(() -> {
            if (piper != null) piper.close();
            piper = null;
        });
    }
}
