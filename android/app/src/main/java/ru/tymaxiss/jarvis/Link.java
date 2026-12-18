package ru.tymaxiss.jarvis;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.Proxy;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import javax.net.ssl.SSLHandshakeException;
import javax.net.ssl.SSLSocket;

/** Dedicated I/O threads. A stalled Wi-Fi link cannot block the UI or grow an audio backlog. */
final class Link {
    interface Listener {
        void message(Link link, JSONObject message);
        void disconnected(Link link, String reason);
    }

    private final Context context;
    private final Listener listener;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ArrayBlockingQueue<byte[]> queue = new ArrayBlockingQueue<>(64);
    private final Socket raw = new Socket(Proxy.NO_PROXY);
    private final AtomicBoolean closed = new AtomicBoolean();
    final Endpoint pc;
    final boolean pairing;
    private volatile boolean retryable;

    boolean retryable() { return retryable; }

    Link(Context context, Endpoint pc, boolean pairing, Listener listener) {
        this.context = context.getApplicationContext();
        this.pc = pc;
        this.pairing = pairing;
        this.listener = listener;
    }

    void open() {
        new Thread(this::read, "jarvis-receive").start();
    }

    private void read() {
        try (SSLSocket socket = Lan.connect(context, raw, pc)) {
            DataOutputStream out = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()));
            DataInputStream in = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            Frames.write(out, json(pairing ? "pair" : "auth", "secret", pc.secret));
            JSONObject hello = new JSONObject(Frames.read(in));
            switch (hello.getString("type")) {
                case "busy":
                    fail("Уже подключён другой телефон. Отключите его на вкладке «Телефон» на ПК.");
                    return;
                case "denied":
                    fail("Код истёк или доступ отозван. Покажите на ПК новый QR-код.");
                    return;
                case "ready":
                    if (pairing) pc.withToken(hello.getString("token")); // validate before use
                    break;
                default:
                    throw new IOException("Unexpected greeting");
            }
            if (closed.get()) return;
            new Thread(() -> write(out), "jarvis-send").start();
            deliver(hello);
            while (!closed.get()) {
                JSONObject event = new JSONObject(Frames.read(in));
                String type = event.getString("type");
                if (type.equals("ready")) throw new IOException("Repeated greeting");
                if (!type.equals("pong") || event.has("screen_mode")) deliver(event);
            }
        } catch (Lan.NoWifi e) {
            transientFailure("Подключите телефон по Wi-Fi к той же локальной сети, что и ПК.");
        } catch (SSLHandshakeException | GeneralSecurityException e) {
            fail("Не удалось проверить сертификат ПК. Проверьте дату и отсканируйте новый QR-код.");
        } catch (IOException e) {
            transientFailure("Нет связи с ПК. Проверьте Wi-Fi, доступ в Джарвисе и брандмауэр Windows.");
        } catch (JSONException | RuntimeException e) {
            fail("Не удалось прочитать ответ ПК. Проверьте версию Джарвиса.");
        }
    }

    private void deliver(JSONObject message) {
        ui.post(() -> {
            if (!closed.get()) listener.message(this, message);
        });
    }

    private void write(DataOutputStream out) {
        try {
            long ping = SystemClock.elapsedRealtime() + 3000;
            while (!closed.get()) {
                long remaining = ping - SystemClock.elapsedRealtime();
                if (remaining <= 0) {
                    Frames.write(out, json("ping"));
                    ping = SystemClock.elapsedRealtime() + 3000;
                } else {
                    byte[] data = queue.poll(remaining, TimeUnit.MILLISECONDS);
                    if (data != null) Frames.write(out, data);
                }
            }
        } catch (IOException | InterruptedException e) {
            transientFailure("Связь с ПК прервалась. Проверьте Wi-Fi.");
        }
    }

    private static byte[] json(String kind, Object... fields) {
        try {
            JSONObject msg = new JSONObject().put("type", kind);
            for (int i = 0; i < fields.length; i += 2) msg.put((String) fields[i], fields[i + 1]);
            return msg.toString().getBytes(StandardCharsets.UTF_8);
        } catch (JSONException e) {
            throw new IllegalArgumentException(e);
        }
    }

    void send(String kind, Object... fields) {
        if (kind.equals("stop")) queue.removeIf(packet -> packet[0] == 1);
        enqueue(json(kind, fields));
    }

    void audio(int turn, short[] samples) {
        enqueue(Frames.audio(turn, samples));
    }

    private void enqueue(byte[] bytes) {
        if (!closed.get() && !queue.offer(bytes)) fail("Wi-Fi не успевает передавать звук. Попробуйте ещё раз.");
    }

    private void transientFailure(String reason) {
        retryable = true;
        fail(reason);
    }

    private void fail(String reason) {
        if (closed.compareAndSet(false, true)) {
            shutdown();
            ui.post(() -> listener.disconnected(this, reason));
        }
    }

    void close() {
        if (closed.compareAndSet(false, true)) shutdown();
    }

    private void shutdown() {
        queue.clear();
        try {
            raw.close();
        } catch (IOException ignored) {}
    }
}
