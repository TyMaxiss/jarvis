package ru.tymaxiss.jarvis;

import android.os.Bundle;
import android.view.WindowManager;

import com.journeyapps.barcodescanner.CaptureActivity;

/** Exclude the one-time pairing code from screenshots and the recent apps view. */
public final class Scanner extends CaptureActivity {
    @Override protected void onCreate(Bundle state) {
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        super.onCreate(state);
    }
}
