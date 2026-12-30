package io.phonepilot.vision;
import android.os.ParcelFileDescriptor;
interface IScreen {
    void destroy() = 16777114;
    ParcelFileDescriptor capture() = 1;
    String foreground() = 2;
    void invalidate(int epoch) = 4;
    boolean act(String command, int width, int height, String focus, int epoch) = 3;
}
