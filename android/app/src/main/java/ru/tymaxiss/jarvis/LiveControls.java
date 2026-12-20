package ru.tymaxiss.jarvis;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.text.InputFilter;
import android.text.InputType;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

/** Buttons are scoped to one authenticated recording, task and step. No PC token is stored here. */
final class LiveControls {
    private static final String[] MODES = {"act", "plan", "guide"};
    private static final int[] BUTTONS = {R.id.mode_act, R.id.mode_plan, R.id.mode_guide};
    private static final int[] HINTS = {R.string.mode_act_hint, R.string.mode_plan_hint, R.string.mode_guide_hint};
    private final Activity host;
    private final SharedPreferences preferences;
    private final Runnable render;
    private Link link;
    private boolean supported;
    private int selected, turn, index;
    private String task = "", phase = "", allSteps = "";
    private AlertDialog editor;

    LiveControls(Activity host, Runnable render) {
        this.host = host;
        this.render = render;
        preferences = host.getPreferences(Context.MODE_PRIVATE);
        String saved = preferences.getString("live_mode", MODES[0]);
        for (int i = 0; i < BUTTONS.length; i++) {
            if (MODES[i].equals(saved)) selected = i;
            int mode = i;
            host.findViewById(BUTTONS[i]).setOnClickListener(v -> {
                selected = mode;
                preferences.edit().putString("live_mode", MODES[mode]).apply();
                render.run();
            });
        }
        host.findViewById(R.id.task_next).setOnClickListener(v -> send("next", ""));
        host.findViewById(R.id.task_pause).setOnClickListener(v ->
                send("paused".equals(phase) ? "resume" : "pause", ""));
        host.findViewById(R.id.task_stop).setOnClickListener(v -> send("stop", ""));
        host.findViewById(R.id.task_steer).setOnClickListener(v -> edit());
        host.findViewById(R.id.task_all).setOnClickListener(v -> {
            closeEditor();
            editor = new AlertDialog.Builder(host).setTitle(R.string.task_show_all).setMessage(allSteps)
                    .setPositiveButton(android.R.string.ok, null).show();
        });
    }

    void connect(Link source, boolean supported) {
        reset();
        this.link = source;
        this.supported = supported;
    }

    void reset() {
        closeEditor();
        task = phase = allSteps = "";
        index = turn = 0;
        visible(R.id.task_panel, false);
    }

    boolean available() {
        // Never downgrade a preview to execution if the previous desktop is still installed.
        return supported || selected == 0;
    }

    void listen(int turn, boolean live) {
        reset();
        this.turn = turn;
        link.send("listen", "id", turn, "mode", live ? "live" : "once",
                "voice_live", available(), "save_choices", true,
                "live_controls", supported, "live_mode", supported ? MODES[selected] : "act");
    }

    void render(boolean live, boolean running) {
        visible(R.id.live_modes, live);
        visible(R.id.mode_hint, live && !controlsVisible());
        label(R.id.mode_hint, host.getString(supported ? HINTS[selected] : R.string.mode_update));
        for (int i = 0; i < BUTTONS.length; i++) {
            TextView button = host.findViewById(BUTTONS[i]);
            boolean chosen = i == selected;
            button.setEnabled(!running && (supported || i == 0));
            button.setSelected(chosen);
            button.setAlpha(supported || i == 0 ? 1f : .45f);
            button.setBackgroundResource(chosen ? R.drawable.selected : 0);
            button.setTextColor(chosen ? 0xFFFFFFFF : 0xFFB5B1CD);
        }
    }

    int workingLabel() {
        if ("paused".equals(phase)) return R.string.task_paused;
        if ("guide".equals(phase)) return R.string.task_your_turn;
        if ("plan".equals(MODES[selected])) return R.string.task_planning;
        if ("guide".equals(MODES[selected])) return R.string.task_preparing;
        return R.string.working;
    }

    private boolean controlsVisible() {
        return "paused".equals(phase) || "guide".equals(phase) || "running".equals(phase);
    }

    void update(JSONObject view) {
        if (!supported || view == null || turn == 0) return;
        String id = view.optString("id");
        JSONArray steps = view.optJSONArray("steps");
        int current = view.optInt("index");
        if (id.isEmpty() || steps == null || current < 0 || current > steps.length() || steps.length() > 48) return;
        if (!id.equals(task)) closeEditor();
        task = id;
        phase = view.optString("phase");
        index = current;
        boolean preview = "done".equals(phase) && "plan".equals(view.optString("mode")) && steps.length() > 0;
        boolean show = controlsVisible();
        if (!show) closeEditor();
        boolean unresolved = "failed".equals(phase) && view.has("issues");
        visible(R.id.task_panel, preview || show || unresolved);
        if (!preview && !show && !unresolved) return;

        boolean[] issues = new boolean[steps.length()];
        JSONArray uncertain = view.optJSONArray("issues");
        if (uncertain != null) {
            for (int i = 0; i < uncertain.length(); i++) {
                int row = uncertain.optInt(i) - 1;
                if (row >= 0 && row < issues.length) issues[row] = true;
            }
        }
        StringBuilder list = new StringBuilder();
        for (int i = 0; i < steps.length(); i++) {
            if (i > 0) list.append('\n');
            list.append(host.getString(R.string.task_list, i + 1, steps.optString(i)));
            if (issues[i]) list.append(host.getString(R.string.task_uncertain));
        }
        allSteps = list.toString();
        boolean paused = "paused".equals(phase), guide = "guide".equals(phase);
        String title = host.getString(R.string.task_wait);
        if (unresolved) title = host.getString(R.string.task_check);
        else if (preview) title = host.getString(R.string.task_plan);
        else if (paused) title = host.getString(R.string.task_paused);
        else if (index > 0) title = host.getString(guide ? R.string.task_guide : R.string.task_running,
                index, steps.length());
        label(R.id.task_title, title);
        String detail = preview ? allSteps : index > 0 ? steps.optString(index - 1) : "";
        String note = view.optString("note");
        if (!unresolved && !note.isEmpty() && !note.equals(title)) detail = note + (detail.isEmpty() ? "" : "\n" + detail);
        visible(R.id.task_detail, !detail.isEmpty());
        label(R.id.task_detail, detail);
        visible(R.id.task_all, (show || unresolved) && steps.length() > 1);
        visible(R.id.task_controls, show);
        visible(R.id.task_next, guide);
        label(R.id.task_pause, host.getString(paused ? R.string.task_resume : R.string.task_pause));
    }

    private void send(String action, String text) {
        if (link == null || turn == 0 || !controlsVisible() || task.isEmpty()) return;
        link.send("live_control", "id", turn, "task", task, "index", index, "action", action, "text", text);
    }

    private void edit() {
        if (!controlsVisible()) return;
        closeEditor();
        if (!"paused".equals(phase)) send("pause", "");
        String original = task;
        EditText text = new EditText(host);
        text.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        text.setImeOptions(EditorInfo.IME_ACTION_SEND | EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        text.setFilters(new InputFilter[] { new InputFilter.LengthFilter(1000) });
        text.setContentDescription(host.getString(R.string.task_correction));
        text.setSaveEnabled(false);
        int padding = Math.round(20 * host.getResources().getDisplayMetrics().density);
        FrameLayout input = new FrameLayout(host);
        input.setPadding(padding, 0, padding, 0);
        input.addView(text);
        editor = new AlertDialog.Builder(host).setTitle(R.string.task_correction)
                .setMessage(R.string.task_correction_info).setView(input)
                .setNegativeButton(R.string.dismiss, null)
                .setPositiveButton(R.string.task_steer, (dialog, which) -> {
                    String value = text.getText().toString().trim();
                    if (!value.isEmpty() && original.equals(task)) send("steer", value);
                }).create();
        text.setOnEditorActionListener((view, action, event) -> {
            if (action != EditorInfo.IME_ACTION_SEND || editor == null) return false;
            editor.getButton(AlertDialog.BUTTON_POSITIVE).performClick();
            return true;
        });
        text.requestFocus();
        editor.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        editor.show();
    }

    void closeEditor() {
        if (editor != null) editor.dismiss();
        editor = null;
    }

    private void visible(int id, boolean show) {
        host.findViewById(id).setVisibility(show ? View.VISIBLE : View.GONE);
    }

    private void label(int id, CharSequence content) {
        TextView view = host.findViewById(id);
        if (!content.equals(view.getText().toString())) view.setText(content);
    }
}
