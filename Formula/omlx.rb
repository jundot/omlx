class Omlx < Formula
  desc "LLM inference server optimized for Apple Silicon"
  homepage "https://github.com/jundot/omlx"
  url "https://github.com/jundot/omlx/archive/refs/tags/v0.8.10rc1.tar.gz"
  sha256 "b3addc3ac8a12b5fd6efe2351cf289ff1e1860fe00de472c97f2069d84a52953"
  license "Apache-2.0"

  head "https://github.com/jundot/omlx.git", branch: "main"

  option "with-custom-kernel",
         "Build native custom kernels for Bonsai, GLM-5.2, MiniMax M3 and Qwen3.5/3.6/4 acceleration"
  option "with-grammar", "Install xgrammar for structured output (requires torch, ~2GB)"

  depends_on "rust" => :build
  # Homebrew: builds use the CLT SDK unless Xcode is required, and mlx links Xcode SDK frameworks (#6566).
  depends_on xcode: :build if build.with?("custom-kernel")
  depends_on arch: :arm64
  depends_on macos: :sequoia
  depends_on "python@3.11"

  # macOS 27 beta's `strip` corrupts dynamic offsets in Mach-O libraries
  # (llvm/llvm-project#203678). Skip Homebrew's post-install clean pass over
  # the venv so it never runs `strip` on the compiled dylibs.
  on_macos do
    skip_clean "libexec" if MacOS.version >= "27"
  end

  # Homebrew: rewriting the @rpath dylib ID of a prebuilt wheel without header room fails the install (#6557).
  preserve_rpath

  # Kokoro's English G2P path uses misaki + spaCy. Bundle the spaCy
  # language model so the first TTS request does not download into the
  # Homebrew venv at runtime.
  resource "en-core-web-sm" do
    url "https://github.com/explosion/spacy-models/releases/download/" \
        "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
    sha256 "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
  end

  service do
    # launchd cannot log a failed exec of bin/omlx (e.g. its venv python was removed),
    # so the shell checks the shebang interpreter and reports into error_log_path.
    bin_path = opt_bin/"omlx"
    run ["/bin/sh", "-c", <<~SH]
      BIN='#{bin_path}'
      IF=$(head -n 1 "$BIN" 2>/dev/null | sed -e 's/^#!//' -e 's/ .*//')
      if [ -n "$IF" ] && [ ! -x "$IF" ]; then
        echo "omlx: interpreter '$IF' is missing - a brew python was upgraded or removed under the keg. Reinstall the formula: brew reinstall omlx" >&2
        exit 1
      fi
      exec "$BIN" serve
    SH
    keep_alive true
    working_dir var
    process_type :interactive
    log_path var/"log/omlx.log"
    error_log_path var/"log/omlx.log"
    # launchd KeepAlive respawns the process, so it is a supervisor in the
    # sense /admin/api/server/restart expects: declare it so the dashboard
    # restart button works under `brew services` instead of returning 503.
    environment_variables PATH: std_service_path_env,
                          OMLX_SUPERVISED: "launchd"
  end

  def install
    confirm_install_without_custom_kernel if build.without?("custom-kernel") && !any_version_installed?

    # Create venv with pip so dependency resolution works properly
    system "python3.11", "-m", "venv", libexec

    # Build native extensions from source with headerpad so Homebrew can
    # rewrite Mach-O install names to absolute Cellar/opt paths. Rust/maturin
    # extension builds (cohere_melody) need the linker flag via RUSTFLAGS;
    # C/C++ extension builds use LDFLAGS.
    ENV.append "LDFLAGS", "-Wl,-headerpad_max_install_names"
    ENV.append "RUSTFLAGS", "-C link-arg=-Wl,-headerpad_max_install_names"

    no_binary = "cohere_melody,pydantic-core,rpds-py,tiktoken"
    pip_flags = []
    if MacOS.version >= "27"
      # macOS 27's dyld requires the LC_SYMTAB string pool to start on an
      # 8-byte boundary; prebuilt Rust wheels aligned to 4 bytes fail dlopen
      # with "mis-aligned LINKEDIT string pool". Build them from source, and
      # keep Cargo/maturin's release stripping off so the beta's broken
      # `strip` (llvm/llvm-project#203678) never touches the fresh dylibs.
      no_binary += ",tokenizers"
      ENV["CARGO_PROFILE_RELEASE_STRIP"] = "false"
      ENV["MATURIN_STRIP"] = "false"
      # Pip reuses locally built wheels even under --no-binary, so a wheel
      # cached before the strip guards existed stays corrupted. Bypass the
      # cache entirely.
      pip_flags << "--no-cache-dir"
    end

    # Every pip step must share these flags; a later step without --no-binary
    # can clobber a source-built package with a prebuilt wheel that fails
    # dlopen on macOS 27 (#2110).
    pip_install = [libexec/"bin/pip", "install", *pip_flags, "--no-binary", no_binary]

    if build.with?("custom-kernel")
      # Execute the compiler rather than looking for it. `xcrun -f metal` only
      # asks whether a file named `metal` is on the search path, and since Xcode
      # 26 that file is a shim that forwards to the separately downloaded Metal
      # toolchain. The shim is present whether or not the toolchain behind it is
      # usable, so the lookup succeeds and the build then fails much later with
      # an opaque CMake error in the metallib targets. Running the compiler is
      # the only check that agrees with whether the build will work.
      unless quiet_system("/usr/bin/xcrun", "metal", "--version")
        odie <<~EOS
          --with-custom-kernel requires the Metal compiler, but `xcrun metal --version` failed.
          It ships with full Xcode, and on current Xcode versions is a separate component:

            xcodebuild -downloadComponent MetalToolchain

          If the component is already installed, a stale xcrun lookup cache causes this
          same failure and is worth clearing first, because it costs nothing:

            rm -f "${TMPDIR:-/tmp}/xcrun_db"

          Otherwise install omlx without the custom kernels: brew install jundot/omlx/omlx
        EOS
      end

      # Each kernel package keeps its sources in <package>/csrc; the package
      # list comes from the tarball itself so any release layout builds.
      unless (buildpath/"omlx/custom_kernels").glob("*/csrc").any?(&:directory?)
        odie "--with-custom-kernel requires oMLX custom kernel sources; use --HEAD or a release that includes them"
      end

      ENV["OMLX_WITH_CUSTOM_KERNEL"] = "1"
      # Pin CMake to the venv's Python; its default discovery can pick a
      # newer unlinked system Python instead. setup.py forwards CMAKE_ARGS
      # to the kernel builds.
      ENV.append "CMAKE_ARGS", "-DPython_EXECUTABLE=#{libexec}/bin/python"
    end

    # [audio] is the only source of mlx-audio and of the Kokoro G2P stack
    # (misaki, spaCy) that the spaCy model check below needs. [cluster] adds
    # zeroconf, the only way the Cluster tab finds NVIDIA prefill helpers.
    extras = build.with?("grammar") ? "audio,cluster,grammar" : "audio,cluster"
    install_spec = "#{buildpath}[#{extras}]"
    system(*pip_install, install_spec)

    if build.with?("custom-kernel")
      # Run from libexec so buildpath's raw omlx/ source tree doesn't shadow
      # the compiled package in the venv's site-packages.
      Dir.chdir(libexec) do
        verify_custom_kernels(libexec/"bin/python")
      end
    end

    # Install the spaCy English model required by misaki for Kokoro TTS.
    # Homebrew's cached resource path is hash-prefixed, which pip rejects
    # as an invalid wheel filename. Copy it back to the canonical basename.
    spacy_model_wheel = buildpath/"en_core_web_sm-3.8.0-py3-none-any.whl"
    cp resource("en-core-web-sm").cached_download, spacy_model_wheel
    system libexec/"bin/pip", "install", "--no-deps",
           spacy_model_wheel
    system libexec/"bin/python", "-c",
           "import spacy; spacy.load('en_core_web_sm')"

    bin.install_symlink Dir[libexec/"bin/omlx"]
  end

  # Both fixups below must run in post_install rather than install because
  # Homebrew's post-install "Cleaning" step rewrites Mach-O install names
  # and deletes every dist-info/RECORD file in the keg as part of its
  # relocation pass. Anything patched inside `def install` is either wiped
  # or invalidated before the user sees it.
  def post_install
    return if build.without?("grammar") && build.without?("custom-kernel")

    python = libexec/"bin/python"
    site = Utils.safe_popen_read(python, "-c",
                                 "import site; print(site.getsitepackages()[0])").chomp
    patch_xgrammar(python, site) if build.with?("grammar")
    fix_custom_kernel_rpaths(python, site) if build.with?("custom-kernel")
  end

  def caveats
    return if build.with?("custom-kernel")

    <<~EOS
      oMLX is installed without the native custom kernels.
      GLM-5.2, MiniMax M3, Bonsai, Qwen3.5/3.6/4 and other models run on much slower
      generic paths and use more memory. To build the kernels (needs full Xcode with
      the Metal toolchain):
        brew reinstall jundot/omlx/omlx --with-custom-kernel
    EOS
  end

  def confirm_install_without_custom_kernel
    opoo <<~EOS
      Installing oMLX without the native custom kernels is not recommended.
      GLM-5.2, MiniMax M3, Bonsai, Qwen3.5/3.6/4 and other models fall back to much
      slower generic paths and use more memory (GLM-5.2 prefill is about 30x slower).
      Install with the kernels instead (needs full Xcode with the Metal toolchain):
        brew install jundot/omlx/omlx --with-custom-kernel
    EOS
    print "Install without the custom kernels and accept the slower speed? [y/N] (cancels in 30s) "
    $stdout.flush
    # Homebrew: builds run on a pseudo-terminal with no EOF, so an untimed read hangs unattended installs.
    answer = $stdin.gets if $stdin.wait_readable(30)
    puts if answer.nil?
    return if %w[y yes].include?(answer.to_s.strip.downcase)

    odie <<~EOS
      Installation cancelled. Install with the custom kernels:
        brew install jundot/omlx/omlx --with-custom-kernel
      To install without them from a script, answer the prompt on stdin:
        echo y | brew install jundot/omlx/omlx
    EOS
  end

  # Patch the macOS arm64 xgrammar wheel so its native binding loads.
  # The 0.1.32+ wheel ships libxgrammar_bindings.dylib with
  # @rpath/libtvm_ffi.dylib but no LC_RPATH pointing at where tvm_ffi
  # installs its native lib, and the dist-info is missing a RECORD
  # entry for the dylib so tvm_ffi's manifest-based lookup fails.
  # Both manifest as RuntimeError("Cannot find library: ...") at
  # `import xgrammar`, which crashes /admin/api/grammar/parsers and
  # hides the Reasoning Parser dropdown. Tracking upstream:
  # jundot/omlx#1005.
  def patch_xgrammar(python, site)
    ohai "Patching xgrammar macOS arm64 wheel"
    tvmlib = Utils.safe_popen_read(python, "-c",
      "import os, tvm_ffi; print(os.path.join(os.path.dirname(tvm_ffi.__file__), 'lib'))").chomp
    dylib = "#{site}/xgrammar/libxgrammar_bindings.dylib"
    dist_dirs = Dir["#{site}/xgrammar-*.dist-info"]

    ohai "  site=#{site}"
    ohai "  tvmlib=#{tvmlib}"
    ohai "  dylib=#{dylib} (exists? #{File.exist?(dylib)})"
    ohai "  dist-info=#{dist_dirs.inspect}"

    odie "xgrammar dylib not found at #{dylib}" unless File.exist?(dylib)
    odie "xgrammar dist-info not found under #{site}" if dist_dirs.empty?

    # Patch 1: add tvm_ffi/lib to the dylib's rpath, then re-codesign so
    # macOS will load the modified dylib.
    rpaths = Utils.safe_popen_read("/usr/bin/otool", "-l", dylib)
    if rpaths.include?(tvmlib)
      ohai "  rpath already points at tvm_ffi/lib"
    else
      ohai "  adding rpath -> #{tvmlib}"
      system "/usr/bin/install_name_tool", "-add_rpath", tvmlib, dylib
      system "/usr/bin/codesign", "--force", "--sign", "-", dylib
    end

    # Patch 2: ensure RECORD lists the dylib so tvm_ffi's manifest-based
    # lookup finds it. Brew's clean pass already deleted every RECORD by
    # the time post_install runs, so we always (re)create one.
    record = "#{dist_dirs.first}/RECORD"
    if File.exist?(record) && File.read(record).include?("libxgrammar_bindings.dylib")
      ohai "  RECORD already lists the dylib"
    else
      ohai "  writing dylib entry to #{record}"
      File.open(record, "a") { |f| f.puts "xgrammar/libxgrammar_bindings.dylib,," }
    end

    # Verify the patch took. Failing here is much less confusing than
    # the user discovering it later via a 500 from the admin route.
    ohai "  verifying import xgrammar..."
    system python, "-c", "import xgrammar; print('xgrammar import OK')"
  end

  # The custom kernel extensions reference @rpath/libmlx.dylib but their
  # only link-time libmlx rpath points into pip's isolated build env, which
  # is dead after install. The import check in `def install` still passes
  # because dyld resolves the dependency against the already-loaded libmlx
  # by install name; the post-install "Cleaning" pass then rewrites
  # libmlx's LC_ID_DYLIB to an absolute Cellar path, which breaks that
  # match, so the kernels silently fail to dlopen at runtime and prefill
  # falls back to the slow path (issue #2233). Stamp the real mlx lib dir
  # as an rpath after the clean pass and re-verify from the final state.
  def fix_custom_kernel_rpaths(python, site)
    ohai "Adding mlx rpath to custom kernel binaries"
    mlx_lib = Utils.safe_popen_read(python, "-c",
      "import os, mlx.core; print(os.path.join(os.path.dirname(mlx.core.__file__), 'lib'))").chomp
    odie "mlx lib dir not found at #{mlx_lib}" unless File.directory?(mlx_lib)
    binaries = Dir["#{site}/omlx/custom_kernels/*/{_ext*.so,lib*_kernel_ops.dylib}"]
    odie "no custom kernel binaries under #{site}/omlx/custom_kernels" if binaries.empty?

    binaries.each do |lib|
      if Utils.safe_popen_read("/usr/bin/otool", "-l", lib).include?(mlx_lib)
        ohai "  #{File.basename(lib)}: mlx rpath already present"
        next
      end
      ohai "  adding rpath to #{File.basename(lib)}"
      system "/usr/bin/install_name_tool", "-add_rpath", mlx_lib, lib
      system "/usr/bin/codesign", "--force", "--sign", "-", lib
    end

    ohai "  verifying custom kernel imports..."
    verify_custom_kernels(python)
  end

  def verify_custom_kernels(python)
    system python, "-c", <<~PYTHON
      from omlx.custom_kernels import native_kernel_status
      status = native_kernel_status()
      failed = {name: report["import_error"] for name, report in status.items()
                if not report["available"]}
      assert status and not failed, failed
    PYTHON
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/omlx --version")
    system libexec/"bin/python", "-c",
           "import pathlib, omlx_web; " \
           "assert (pathlib.Path(omlx_web.__file__).parent / 'templates/dashboard.html').is_file()"
    system libexec/"bin/python", "-c",
           "import spacy; spacy.load('en_core_web_sm')"
    verify_custom_kernels(libexec/"bin/python") if build.with?("custom-kernel")
  end
end
