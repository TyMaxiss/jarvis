package ru.tymaxiss.jarvis;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.provider.Settings;
import android.view.View;
import android.view.WindowManager;
import android.widget.ImageButton;
import android.widget.PopupMenu;
import android.widget.ScrollView;
import android.widget.TextView;

import com.journeyapps.barcodescanner.ScanIntentResult;
import com.journeyapps.barcodescanner.ScanOptions;

import org.json.JSONObject;

import java.io.IOException;
import java.security.GeneralSecurityException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity implements Link.Listener, Microphone.Listener {
    private static final int CAMERA = 101, RECORD = 102, SCAN = 103;
    private final ExecutorService storage = Executors.newSingleThreadExecutor();
    private PairStore store;
    private Endpoint saved, scanned;
    private Link link;
    private Microphone mic;
    private Speech speech;
    private OrbView orb;
    private AlertDialog confirmation;
    private String question = "";
    private int turn, phase;
    private boolean foreground, ready, live, active, stopping, muted, heard;
    private boolean reconnect = true;
    private boolean startOnGrant;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.main);
        orb = findViewById(R.id.orb);
        store = new PairStore(this);
        muted = getPreferences(MODE_PRIVATE).getBoolean("muted", false);
        speech = new Speech(this, this::render);
        orb.setOnClickListener(v -> {
            if (active || speech.speaking()) stop();
            else if (ready && !stopping) request(RECORD);
        });
        findViewById(R.id.scan).setOnClickListener(v -> request(CAMERA));
        findViewById(R.id.retry).setOnClickListener(v -> connect(saved, false));
        findViewById(R.id.menu).setOnClickListener(this::menu);
        findViewById(R.id.sound).setOnClickListener(v -> {
            muted = !muted;
            getPreferences(MODE_PRIVATE).edit().putBoolean("muted", muted).apply();
            if (muted) speech.stop();
            render();
        });
        findViewById(R.id.once).setOnClickListener(v -> mode(false));
        findViewById(R.id.live).setOnClickListener(v -> mode(true));
        chooseMode();
        storage.execute(() -> {
            Endpoint pc = store.load();
            runOnUiThread(() -> {
                if (isDestroyed() || link != null || scanned != null) return;
                saved = pc;
                resumeLink();
            });
        });
    }

    private void menu(View anchor) {
        PopupMenu options = new PopupMenu(this, anchor);
        options.getMenu().add(R.string.scan).setOnMenuItemClickListener(item -> {
            stop();
            request(CAMERA);
            return true;
        });
        options.getMenu().add(R.string.forget).setOnMenuItemClickListener(item -> {
            stop();
            new AlertDialog.Builder(this).setTitle(R.string.forget).setMessage(R.string.forget_pc)
                    .setNegativeButton(R.string.dismiss, null)
                    .setPositiveButton(R.string.forget, (dialog, button) -> {
                        disconnect();
                        saved = null;
                        storage.execute(store::forget);
                        error("");
                        render();
                    }).show();
            return true;
        });
        options.show();
    }

    private String permission(int request) {
        return request == CAMERA ? Manifest.permission.CAMERA : Manifest.permission.RECORD_AUDIO;
    }

    private void request(int action) {
        if (checkSelfPermission(permission(action)) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{permission(action)}, action);
        } else if (action == CAMERA) {
            Intent intent = new ScanOptions().setCaptureActivity(Scanner.class)
                    .setDesiredBarcodeFormats(ScanOptions.QR_CODE).setOrientationLocked(false)
                    .setBeepEnabled(false).setBarcodeImageEnabled(false)
                    .setPrompt(getString(R.string.scanner)).createScanIntent(this);
            startActivityForResult(intent, SCAN);
        } else if (ready && !active && foreground) {
            listen();
        }
    }

    @Override public void onRequestPermissionsResult(int code, String[] permissions, int[] grants) {
        super.onRequestPermissionsResult(code, permissions, grants);
        if (code != CAMERA && code != RECORD) return;
        if (grants.length == 0 || grants[0] != PackageManager.PERMISSION_GRANTED) {
            new AlertDialog.Builder(this).setTitle(R.string.permission)
                    .setMessage(code == RECORD ? R.string.mic_permission : R.string.camera_permission)
                    .setNegativeButton(R.string.dismiss, null)
                    .setPositiveButton(R.string.settings, (dialog, button) -> startActivity(
                            new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.parse("package:" + getPackageName())))).show();
        } else if (code == RECORD && !foreground) {
            startOnGrant = ready;
        } else {
            request(code);
        }
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent intent) {
        super.onActivityResult(requestCode, resultCode, intent);
        if (requestCode == SCAN && resultCode == RESULT_OK && intent != null) {
            pair(ScanIntentResult.parseActivityResult(resultCode, intent).getContents());
        }
    }

    void pair(String code) {
        try {
            scanned = Endpoint.parse(code);
            resumeLink();
        } catch (IllegalArgumentException ex) {
            scanned = null;
            reconnect = false;
            error(getString(R.string.qr_error));
            render();
        }
    }

    @Override protected void onResume() {
        super.onResume();
        foreground = true;
        resumeLink();
        if (startOnGrant) {
            startOnGrant = false;
            if (ready) request(RECORD);
        }
    }

    private void resumeLink() {
        if (!foreground) return;
        if (scanned != null) {
            connect(scanned, true);
            scanned = null;
        } else if (link == null && saved != null && reconnect) {
            connect(saved, false);
        } else {
            render();
        }
    }

    @Override protected void onPause() {
        foreground = false;
        stop();
        super.onPause();
    }

    @Override protected void onStop() {
        startOnGrant = false;
        reconnect = true;
        disconnect();
        super.onStop();
    }

    @Override protected void onDestroy() {
        disconnect();
        speech.close();
        storage.shutdown();
        super.onDestroy();
    }

    private void connect(Endpoint pc, boolean pairing) {
        if (pc == null) return;
        disconnect();
        reconnect = false;
        link = new Link(this, pc, pairing, this);
        error("");
        render();
        link.open();
    }

    private void disconnect() {
        Link old = link;
        link = null;
        if (old != null) old.close();
        ready = false;
        active = stopping = false;
        turn = 0;
        closeMic();
        dismissQuestion();
        speech.stop();
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        visible(R.id.transcript, false);
        label(R.id.heard, "");
        label(R.id.reply, "");
    }

    @Override public void disconnected(Link source, String reason) {
        if (source != link) return;
        disconnect();
        render();
        error(reason);
    }

    private void connected(Link source, JSONObject message) {
        if (source.pairing) {
            String token = message.optString("token");
            saved = Endpoint.parse(source.pc.withToken(token));
            storage.execute(() -> {
                try {
                    store.save(source.pc, token);
                } catch (GeneralSecurityException | IOException | RuntimeException e) {
                    runOnUiThread(() -> {
                        if (source == link) error(getString(R.string.store_error));
                    });
                }
            });
        }
        ready = true;
        label(R.id.computer, message.optString("computer", getString(R.string.linked)));
        ((ScrollView) findViewById(R.id.scroll)).scrollTo(0, 0);
        render();
    }

    private void mode(boolean nextLive) {
        if (active || stopping || speech.speaking()) return;
        live = nextLive;
        chooseMode();
        render();
    }

    private void chooseMode() {
        for (int id : new int[]{R.id.once, R.id.live}) {
            boolean chosen = (id == R.id.live) == live;
            TextView button = findViewById(id);
            button.setSelected(chosen);
            button.setBackgroundResource(chosen ? R.drawable.selected : 0);
            button.setTextColor(chosen ? 0xFFFFFFFF : 0xFFB5B1CD);
        }
    }

    private void listen() {
        turn++;
        active = true;
        heard = false;
        phase = R.string.opening;
        error("");
        visible(R.id.transcript, false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        render();
        link.send("listen", "id", turn, "mode", live ? "live" : "once");
    }

    private void stop() {
        if (!active && !speech.speaking()) return;
        stopping = active;
        closeMic();
        speech.stop();
        dismissQuestion();
        if (link != null) link.send("stop", "id", turn);
        render();
    }

    private void openMic() {
        if (mic != null || !active || !foreground || stopping) return;
        mic = new Microphone(link, turn, this);
        mic.start();
    }

    private void closeMic() {
        if (mic != null) mic.close();
        mic = null;
        orb.volume(0);
    }

    @Override public void failed(Microphone source) {
        runOnUiThread(() -> {
            if (source != mic) return;
            stop();
            error(getString(R.string.mic_error));
        });
    }

    @Override public void level(Microphone source, float rms) {
        runOnUiThread(() -> {
            if (source == mic) orb.volume(rms);
        });
    }

    @Override public void message(Link source, JSONObject msg) {
        if (source != link) return;
        String type = msg.optString("type");
        if (type.equals("ready")) {
            connected(source, msg);
            return;
        }
        if (!ready || turn == 0 || msg.optInt("id") != turn || (stopping && !type.equals("idle"))) return;
        String text = msg.optString("text");
        switch (type) {
            case "listening":
                phase = R.string.listen;
                openMic();
                break;
            case "capturing":
                phase = R.string.capture;
                break;
            case "recognizing":
                phase = R.string.recognize;
                if (!live) closeMic();
                break;
            case "processing":
                phase = R.string.working;
                break;
            case "heard":
                heard = true;
                label(R.id.heard, text);
                label(R.id.reply, "");
                visible(R.id.transcript, true);
                visible(R.id.author, false);
                visible(R.id.reply, false);
                break;
            case "say":
                showReply(text);
                int id = turn;
                Runnable ack = () -> {
                    if (source == link) source.send("played", "id", id, "utterance", msg.optInt("utterance"));
                };
                if (muted || !foreground) ack.run();
                else speech.say(text, ack);
                break;
            case "silence":
                speech.stop();
                break;
            case "result":
                showReply(text);
                break;
            case "confirm":
                confirm(msg.optString("question"), text);
                break;
            case "confirmed":
                if (question.equals(msg.optString("question"))) dismissQuestion();
                break;
            case "error":
                error(text);
                break;
            case "idle":
                if (!live && !heard && !stopping && !msg.optBoolean("cancelled")) {
                    error(getString(R.string.nothing_heard));
                }
                active = stopping = false;
                closeMic();
                dismissQuestion();
                break;
            default:
                return;
        }
        render();
    }

    private void showReply(String text) {
        label(R.id.reply, text);
        visible(R.id.author, true);
        visible(R.id.reply, true);
    }

    private void confirm(String key, String text) {
        if (!active || !foreground || key.isEmpty()) return;
        dismissQuestion();
        question = key;
        confirmation = new AlertDialog.Builder(this)
                .setTitle(R.string.question).setMessage(text)
                .setNegativeButton(R.string.dismiss, (dialog, which) -> answer(key, false))
                .setPositiveButton(R.string.yes, (dialog, which) -> answer(key, true))
                .setOnCancelListener(dialog -> answer(key, false)).show();
        confirmation.getButton(AlertDialog.BUTTON_POSITIVE).setFilterTouchesWhenObscured(true);
    }

    private void answer(String key, boolean yes) {
        if (active && foreground && question.equals(key)) {
            link.send("answer", "id", turn, "question", key, "yes", yes);
        }
        dismissQuestion();
    }

    private void dismissQuestion() {
        question = "";
        if (confirmation != null) confirmation.dismiss();
        confirmation = null;
    }

    private void label(int id, CharSequence content) {
        ((TextView) findViewById(id)).setText(content);
    }

    private void visible(int id, boolean show) {
        findViewById(id).setVisibility(show ? View.VISIBLE : View.GONE);
    }

    private void error(String message) {
        label(R.id.error, message);
        visible(R.id.error, !message.isEmpty());
        if (!message.isEmpty()) ((ScrollView) findViewById(R.id.scroll)).scrollTo(0, 0);
    }

    private void render() {
        if (isDestroyed()) return;
        boolean connecting = link != null && !ready;
        visible(R.id.dot, ready);
        visible(R.id.connected, ready);
        visible(R.id.setup, !ready);
        visible(R.id.menu, ready || saved != null);
        visible(R.id.sound, ready);
        if (!ready) {
            label(R.id.computer, getString(connecting ? R.string.connecting : R.string.local));
            label(R.id.title, getString(connecting ? R.string.connecting : R.string.connect));
            visible(R.id.retry, !connecting && saved != null);
            findViewById(R.id.scan).setEnabled(!connecting);
            findViewById(R.id.scan).setBackgroundResource(saved == null ? R.drawable.button : R.drawable.neutral);
            return;
        }
        boolean running = active || speech.speaking();
        if (!running) getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        orb.running(running);
        orb.setEnabled(!stopping);
        findViewById(R.id.once).setEnabled(!running);
        findViewById(R.id.live).setEnabled(!running);
        int state = !active ? R.string.start : phase;
        if (speech.speaking()) state = R.string.speaking;
        if (stopping) state = R.string.stopping;
        label(R.id.state, getString(state));
        label(R.id.hint, getString(running ? R.string.active_info : live ? R.string.live_info : R.string.once_info));
        ImageButton audio = findViewById(R.id.sound);
        audio.setImageResource(muted ? R.drawable.ic_mute : R.drawable.ic_audio);
        audio.setContentDescription(getString(muted ? R.string.speech : R.string.mute));
        visible(R.id.voice_note, !muted && !speech.available());
    }
}
