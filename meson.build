project('dynbatch', 'c', default_options: ['c_std=gnu17', 'warning_level=2'])

# Where the model and the sentences are, compiled in so that the programs
# run from any directory.
add_project_arguments(
  '-DMODEL_FILE="@0@/third_party/all-MiniLM-L6-v2.onnx"'.format(meson.current_source_dir()),
  '-DSENTENCES_FILE="@0@/data/sentences.tok"'.format(meson.current_source_dir()),
  language: 'c',
)

cc = meson.get_compiler('c')
threads = dependency('threads')
libm = cc.find_library('m', required: false)

# ONNX Runtime, where tools/get_model.sh puts it.
ort_dir = meson.current_source_dir() / 'third_party/onnxruntime'
ort_lib = cc.find_library('onnxruntime', dirs: [ort_dir / 'lib'], required: false)
if not ort_lib.found()
  error('ONNX Runtime is missing: run tools/get_model.sh first')
endif
onnxruntime = declare_dependency(
  dependencies: [ort_lib],
  compile_args: ['-isystem', ort_dir / 'include'],
)

dynbatch = static_library(
  'dynbatch',
  ['src/server.c', 'src/model.c', 'src/model_fake.c', 'src/sentences.c'],
  dependencies: [threads, onnxruntime],
)

executable('bench', 'src/bench.c', link_with: dynbatch, dependencies: [threads])

inc = include_directories('src')

# Every test is tests/NAME.c. The timeout is what turns a deadlock into a
# failed test instead of a hung one.
tests = ['test_queue', 'test_fail', 'test_correct']

foreach t : tests
  exe = executable(
    t,
    'tests/@0@.c'.format(t),
    include_directories: inc,
    link_with: dynbatch,
    dependencies: [threads, libm],
  )
  test(t, exe, timeout: 20)
endforeach
