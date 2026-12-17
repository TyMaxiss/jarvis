package ru.tymaxiss.jarvis;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** UI-owned queue. Only the worker touches Piper, even across Activity recreation. */
final class Speech {
    private static final ExecutorService worker = Executors.newSingleThreadExecutor(
            job -> new Thread(job, "jarvis-piper"));
    private final Context app;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable changed;
    private final Map<Playback, Runnable> playing = new LinkedHashMap<>();
    private Piper piper;
    private boolean available = true;
    private boolean closed;

    Speech(Context context, Runnable changed) {
        app = context.getApplicationContext();
        this.changed = changed;
    }

    boolean available() { return available; }
    boolean speaking() { return !playing.isEmpty(); }

    void say(String text, Runnable done) {
        if (closed || text.isEmpty()) {
            done.run();
            return;
        }
        Playback reply = new Playback();
        playing.put(reply, done);
        worker.execute(() -> speak(reply, text));
    }

    private void speak(Playback reply, String text) {
        boolean success = false;
        try (reply) {
            for (String part : SpeechText.split(text)) {
                if (reply.cancelled()) return;
                if (piper == null) piper = new Piper(app);
                if (reply.cancelled()) return;
                reply.play(piper.generate(part));
            }
            reply.awaitEnd();
            success = true;
        } catch (IOException | RuntimeException | LinkageError ignored) {
            // Text stays available on devices with a missing native library or broken audio output.
        } finally {
            boolean ok = success;
            ui.post(() -> finish(reply, ok));
        }
    }

    private void finish(Playback reply, boolean success) {
        Runnable done = playing.remove(reply);
        if (done == null) return; // stop() already acknowledged this reply.
        available = success;
        done.run();
        changed.run();
    }

    void stop() {
        for (Playback reply : playing.keySet()) reply.cancel();
        for (Runnable done : playing.values()) done.run();
        playing.clear();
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
