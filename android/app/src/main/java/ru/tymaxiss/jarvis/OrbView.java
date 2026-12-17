package ru.tymaxiss.jarvis;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.util.AttributeSet;
import android.view.View;
import android.widget.Button;

/** A single start/stop control. The outer ring shows real microphone levels. */
public final class OrbView extends View {
    private final Paint brush = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Shader halo = new RadialGradient(0, 0, 115,
            new int[]{0x766955EC, 0x426955EC, 0x006955EC}, new float[]{0f, .66f, 1f}, Shader.TileMode.CLAMP);
    private final Shader orb = new LinearGradient(-38, -71, 41, 69,
            new int[]{0xFFA497FF, 0xFF7054EB, 0xFF4324AE}, null, Shader.TileMode.CLAMP);
    private final Shader active = new LinearGradient(0, -72, 0, 72,
            new int[]{0xFF9785FD, 0xFF4F34C7}, null, Shader.TileMode.CLAMP);
    private final int[] bars = {5, 14, 23, 11, 6};
    private boolean running;
    private float level;

    public OrbView(Context context, AttributeSet attrs) {
        super(context, attrs);
    }

    @Override public CharSequence getAccessibilityClassName() {
        return Button.class.getName();
    }

    void running(boolean value) {
        if (value == running) return;
        running = value;
        setContentDescription(getContext().getString(running ? R.string.stop : R.string.start));
        level = 0;
        invalidate();
    }

    void volume(float rms) {
        level = Math.max(rms, level * .78f);
        invalidate();
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        canvas.save();
        canvas.translate(getWidth() / 2f, getHeight() / 2f);
        float scale = Math.min(getWidth(), getHeight()) / 230f;
        canvas.scale(scale, scale);
        brush.setStyle(Paint.Style.FILL);
        brush.setShader(halo);
        canvas.drawCircle(0, 0, 115, brush);
        brush.setShader(null);
        brush.setStyle(Paint.Style.STROKE);
        brush.setColor(isFocused() ? 0xFFDDDBFF : 0x503E376F);
        brush.setStrokeWidth(isFocused() ? 2 : 1);
        canvas.drawCircle(0, 0, 99 + level * 10, brush);
        brush.setColor(running ? 0xAAA896FF : 0x636858C4);
        brush.setStrokeWidth(running ? 2.5f : 1);
        canvas.drawCircle(0, 0, 84 + level * 12, brush);
        if (isPressed()) canvas.scale(.96f, .96f);
        brush.setShader(running ? active : orb);
        brush.setStyle(Paint.Style.FILL);
        canvas.drawCircle(0, 0, 72, brush);
        brush.setShader(null);
        brush.setColor(0x66DED9FF);
        brush.setStyle(Paint.Style.STROKE);
        brush.setStrokeWidth(1.3f);
        canvas.drawCircle(0, 0, 72, brush);
        brush.setColor(Color.WHITE);
        if (running) {
            brush.setStyle(Paint.Style.FILL);
            canvas.drawRoundRect(-17, -17, 17, 17, 7, 7, brush);
        } else {
            brush.setStrokeWidth(5.5f);
            brush.setStrokeCap(Paint.Cap.ROUND);
            for (int i = 0; i < bars.length; i++) {
                float x = 12f * (i - 2);
                canvas.drawLine(x, -bars[i], x, bars[i], brush);
            }
        }
        canvas.restore();
    }

    @Override protected void drawableStateChanged() {
        super.drawableStateChanged();
        invalidate();
    }
}
