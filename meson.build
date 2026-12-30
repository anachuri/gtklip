project(
  'gtklip',
  'c',
  version: '0.1.2',
  default_options: ['c_std=c11', 'warning_level=2'],
)

fs = import('fs')
cc = meson.get_compiler('c')

gtk = dependency('gtk4')
pixbuf = dependency('gdk-pixbuf-2.0')
glib = dependency('glib-2.0')
libm = cc.find_library('m', required: false)

sqlite = dependency('sqlite3', required: false)
if not sqlite.found()
  sqlite_lib = cc.find_library('sqlite3', required: false)
  if sqlite_lib.found() and cc.has_header('sqlite3.h')
    sqlite = declare_dependency(dependencies: sqlite_lib)
  else
    foreach soname : [
      '/usr/lib/x86_64-linux-gnu/libsqlite3.so.0',
      '/lib/x86_64-linux-gnu/libsqlite3.so.0',
      '/usr/lib64/libsqlite3.so.0',
      '/usr/lib/libsqlite3.so.0',
    ]
      if not sqlite.found() and fs.exists(soname)
        sqlite = declare_dependency(
          include_directories: include_directories('third_party/sqlite'),
          link_args: [soname],
        )
      endif
    endforeach
  endif
endif
if not sqlite.found()
  error('No se encontró SQLite. Instalá libsqlite3-dev (pkg-config sqlite3) o libsqlite3.so.0.')
endif

is_windows = host_machine.system() == 'windows'

ort = dependency('onnxruntime', required: false)
if not ort.found()
  ort = dependency('libonnxruntime', required: false)
endif
ort_rpath = ''
if not ort.found()
  ort_libdir = meson.current_source_dir() / 'third_party' / 'onnxruntime' / 'lib'
  if is_windows
    ort_libfile = 'onnxruntime.dll'
  else
    ort_libfile = 'libonnxruntime.so'
  endif
  if not fs.exists('third_party/onnxruntime/lib' / ort_libfile)
    error('No se encontró ONNX Runtime. Instalá un .pc onnxruntime o ejecutá scripts/fetch-deps.sh.')
  endif
  if is_windows
    ort = declare_dependency(
      include_directories: include_directories('third_party/onnxruntime/include'),
      link_args: ['-L' + ort_libdir, '-l:onnxruntime.dll'],
    )
  else
    ort = declare_dependency(
      include_directories: include_directories('third_party/onnxruntime/include'),
      link_args: ['-L' + ort_libdir, '-lonnxruntime'],
    )
    ort_rpath = ort_libdir
  endif
endif

inc = include_directories('src')
core = files(
  'src/common.c',
  'src/log_file.c',
  'src/paths.c',
  'src/indexer/db.c',
  'src/indexer/missing.c',
  'src/indexer/media_info.c',
  'src/indexer/frame_extractor.c',
  'src/indexer/preview.c',
  'src/indexer/cut.c',
  'src/indexer/pipeline.c',
  'src/search/cosine_similarity.c',
  'src/search/search.c',
  'src/search/ivf.c',
  'src/inference/ort_util.c',
  'src/inference/clip_vision.c',
  'src/inference/mclip_text.c',
  'src/inference/whisper_rt.c',
  'src/indexer/transcribe.c',
)

whisper_dir = get_option('whisper_dir')
if whisper_dir == ''
  whisper_dir = 'third_party/whisper.cpp'
endif
whisper_inc = include_directories(whisper_dir)
whisper_lib = meson.current_source_dir() / whisper_dir / 'libwhisper.a'
if not fs.exists(whisper_lib)
  error('No se encontró whisper.cpp. Ejecutá scripts/fetch-deps.sh o pasá -Dwhisper_dir.')
endif
whisper = declare_dependency(
  include_directories: whisper_inc,
  link_args: [whisper_lib],
  dependencies: [cc.find_library('stdc++'), cc.find_library('pthread'), libm],
)

soup = dependency('libsoup-3.0', required: false)
if not soup.found()
  error('No se encontró libsoup-3.0. Instalá libsoup-3.0-dev o el paquete equivalente de tu distribución.')
endif

install_data(
  'gtklip.png',
  install_dir: join_paths(get_option('datadir'), 'icons', 'hicolor', 'scalable', 'apps'),
  rename: 'io.github.anachuri.gtklip.png',
)
install_data(
  'data/io.github.anachuri.gtklip.desktop',
  install_dir: join_paths(get_option('datadir'), 'applications'),
)
install_data(
  'data/io.github.anachuri.gtklip.metainfo.xml',
  install_dir: join_paths(get_option('datadir'), 'metainfo'),
)

executable(
  'gtklip',
  sources: ['src/main.c', 'src/model_download.c', 'src/ui/window.c', 'src/ui/search_bar.c', 'src/ui/color_scheme.c', 'src/ui/onboarding.c', core],
  include_directories: inc,
  dependencies: [gtk, pixbuf, glib, sqlite, soup, ort, whisper, libm],
  build_rpath: ort_rpath,
  gui_app: true,
  install: true,
)

test_cosine = executable(
  'test_cosine',
  sources: ['tests/test_cosine.c', 'src/search/cosine_similarity.c'],
  include_directories: inc,
  dependencies: [libm],
)
test('cosine', test_cosine, suite: 'fast')

test_errors = executable(
  'test_errors',
  sources: ['tests/test_errors.c', 'src/common.c'],
  include_directories: inc,
  dependencies: [glib, libm],
)
test('errors', test_errors, suite: 'fast')

test_color = executable(
  'test_color_scheme',
  sources: ['tests/test_color_scheme.c', 'src/ui/color_scheme.c'],
  include_directories: inc,
  dependencies: [gtk, glib],
)
test('color-scheme', test_color, suite: 'fast')

test_db = executable(
  'test_db',
  sources: ['tests/test_db.c', 'src/common.c', 'src/paths.c', 'src/indexer/db.c', 'src/indexer/missing.c'],
  include_directories: inc,
  dependencies: [glib, sqlite, libm],
)
test('db', test_db, suite: 'fast')

test_frames = executable(
  'test_frames',
  sources: ['tests/test_frames.c', 'src/common.c', 'src/indexer/frame_extractor.c'],
  include_directories: inc,
  dependencies: [glib, libm],
)
test('frames', test_frames, suite: 'fast')

test_ivf = executable(
  'test_ivf',
  sources: [
    'tests/test_ivf.c',
    'src/common.c',
    'src/indexer/db.c',
    'src/search/cosine_similarity.c',
    'src/search/ivf.c',
  ],
  include_directories: inc,
  dependencies: [glib, sqlite, libm],
)
test('ivf', test_ivf, suite: 'fast')

test_preview = executable(
  'test_preview',
  sources: ['tests/test_preview.c', 'src/common.c', 'src/paths.c', 'src/indexer/preview.c'],
  include_directories: inc,
  dependencies: [glib, pixbuf, libm],
)
test('preview', test_preview, suite: 'fast')

test_cut = executable(
  'test_cut',
  sources: ['tests/test_cut.c', 'src/common.c', 'src/indexer/cut.c'],
  include_directories: inc,
  dependencies: [glib, dependency('gio-2.0'), libm],
)
test('cut', test_cut, suite: 'fast')

test_model_download = executable(
  'test_model_download',
  sources: ['tests/test_model_download.c', 'src/model_download.c', 'src/common.c', 'src/paths.c'],
  include_directories: inc,
  dependencies: [glib, soup, libm],
)
test('model-download', test_model_download, suite: 'fast')

test_mclip = executable(
  'test_mclip',
  sources: [
    'tests/test_mclip.c',
    'src/common.c',
    'src/paths.c',
    'src/inference/ort_util.c',
    'src/inference/mclip_text.c',
  ],
  include_directories: inc,
  dependencies: [glib, ort, libm],
  build_rpath: ort_rpath,
)
test('mclip', test_mclip, suite: 'models', timeout: 30)

executable(
  'bench_index',
  sources: ['tests/bench_index.c', core],
  include_directories: inc,
  dependencies: [glib, pixbuf, dependency('gio-2.0'), sqlite, ort, whisper, libm],
  build_rpath: ort_rpath,
)

test_semantic = executable(
  'test_semantic',
  sources: ['tests/test_semantic.c', core],
  include_directories: inc,
  dependencies: [glib, pixbuf, dependency('gio-2.0'), sqlite, ort, whisper, libm],
  build_rpath: ort_rpath,
)
test('semantic', test_semantic, suite: 'slow', timeout: 900)
