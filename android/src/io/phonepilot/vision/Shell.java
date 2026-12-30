package io.phonepilot.vision;

import android.os.ParcelFileDescriptor;
import java.io.*;
import java.util.concurrent.*;
import java.util.regex.*;

public final class Shell extends IScreen.Stub {
  private final ScheduledExecutorService timer = Executors.newSingleThreadScheduledExecutor();

  private void run(OutputStream out, String... args) throws Exception {
    Process p = new ProcessBuilder(args).redirectError(new File("/dev/null")).start();
    ScheduledFuture<?> kill = timer.schedule(p::destroyForcibly, 4, TimeUnit.SECONDS);
    try (InputStream in = p.getInputStream()) {
      byte[] buffer = new byte[32768];
      for (int n; (n = in.read(buffer)) != -1; ) out.write(buffer, 0, n);
      if (p.waitFor() != 0) throw new IOException();
    } finally {
      kill.cancel(false);
      p.destroy();
    }
  }

  public void destroy() {
    System.exit(0);
  }

  public ParcelFileDescriptor capture() {
    try {
      ParcelFileDescriptor[] stream = ParcelFileDescriptor.createPipe();
      new Thread(
              () -> {
                try (OutputStream out = new ParcelFileDescriptor.AutoCloseOutputStream(stream[1])) {
                  run(out, "screencap", "-p");
                } catch (Exception ignored) {
                }
              })
          .start();
      return stream[0];
    } catch (Exception e) {
      return null;
    }
  }

  public String foreground() {
    try {
      ByteArrayOutputStream data = new ByteArrayOutputStream();
      run(data, "dumpsys", "window");
      Matcher m =
          Pattern.compile("mCurrentFocus=Window\\{[^\\n]*? u[0-9]+ ([a-zA-Z0-9._]+/[^ }\\n]+)")
              .matcher(data.toString("UTF-8"));
      if (m.find()) {
        // Refuse visible split/freeform tasks when the OS reports them.
        data.reset();
        run(data, "dumpsys", "activity", "activities");
        String tasks = data.toString("UTF-8");
        for (String line : tasks.split("\n")) {
          if ((line.contains("visible=true") || line.contains("visibleRequested=true"))
              && (line.contains("mode=split")
                  || line.contains("mode=multi-window")
                  || line.contains("mode=freeform"))) return "";
        }
        return m.group(1);
      }
    } catch (Exception ignored) {
    }
    return "";
  }

  private final java.util.concurrent.atomic.AtomicInteger generation =
      new java.util.concurrent.atomic.AtomicInteger();

  public void invalidate(int epoch) {
    generation.accumulateAndGet(epoch, Math::max);
  }

  public boolean act(String value, int w, int h, String focus, int epoch) {
    try {
      if (w <= 0
          || h <= 0
          || w > 16000
          || h > 16000
          || focus == null
          || focus.isEmpty()
          || !focus.equals(foreground())) return false;
      Command command = new Command(value);
      if (epoch != generation.get()) return false;
      run(new ByteArrayOutputStream(), command.args(w, h));
      return true;
    } catch (Exception e) {
      return false;
    }
  }
}
