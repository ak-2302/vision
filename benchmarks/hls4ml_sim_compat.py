"""hls4ml 1.3.1 の C++ シミュレーション用互換処理。"""

import platform
import re
import shlex
import sys
from pathlib import Path


def prepare_simulation(project_dir):
    """一時生成物を変更する。合成用 RTL の検証には使用しない。"""
    project = Path(project_dir)
    firmware = project / "firmware"
    build_script = project / "build_lib.sh"
    script = build_script.read_text(encoding="utf-8")
    stamp = re.search(r"^LIB_STAMP=(\w+)$", script, flags=re.MULTILINE)
    if not stamp or "-O3" not in script:
        raise RuntimeError("build_lib.sh が想定と異なります")
    compact_fill_buffers(firmware)
    split_simulation_layers(firmware)
    parameters = firmware / "parameters.h"
    source = parameters.read_text(encoding="utf-8")
    source, count = re.subn(r"^const (ap_uint<[^\n]+> config\d+::pixels\[\] = )",
                            r"inline const \1", source, flags=re.MULTILINE)
    if count != 53:
        raise RuntimeError("生成された pixels 定義の形式が想定と異なります")
    source = re.sub(r"^const ", "inline const ", source, flags=re.MULTILINE)
    source = re.sub(r"^unsigned (config\d+_)", r"inline unsigned \1", source, flags=re.MULTILINE)
    parameters.write_text(source, encoding="utf-8")
    for name in ("nnet_conv2d_latency.h", "nnet_dense_latency.h"):
        header = firmware / "nnet_utils" / name
        source = header.read_text(encoding="utf-8")
        source, count = re.subn(
            r"typename CONFIG_T::accum_t mult\[([^\]]+)\];",
            r"std::vector<typename CONFIG_T::accum_t> mult(\1);", source
        )
        if count != 1:
            raise RuntimeError(f"{name} の積和配列が想定と異なります")
        header.write_text("#include <vector>\n" + source, encoding="utf-8")
    if platform.system() == "Darwin":
        for name in ("ap_int_special.h", "ap_fixed_special.h"):
            header = firmware / "ap_types" / name
            source = header.read_text(encoding="utf-8")
            declaration = "namespace std {\ntemplate<typename _Tp> class complex;\n}"
            if source.count(declaration) != 1:
                raise RuntimeError(f"{name} が想定と異なります")
            header.write_text(source.replace(declaration, "#include <complex>"), encoding="utf-8")
    build = """import concurrent.futures
import os
import subprocess
from pathlib import Path

root = Path.cwd()
flags = ["g++", "-O2", "-w", "-fPIC", "-std=c++17", "-Ifirmware/ap_types/",
         '-DWEIGHTS_DIR="' + str(root / "firmware/weights") + '"']
sources = [Path("firmware/myproject.cpp"), Path("myproject_bridge.cpp")]
sources.extend(sorted(Path("firmware").glob("vision_csim_*.cpp")))

def compile_source(source):
    obj = Path(source.stem + ".o")
    subprocess.run([*flags, "-c", str(source), "-o", str(obj)], check=True)
    return str(obj)

with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get("VISION_HLS_BUILD_JOBS", "3"))) as pool:
    objects = list(pool.map(compile_source, sources))
subprocess.run(["g++", "-shared", *objects, "-o", "firmware/myproject-STAMP.so"], check=True)
"""
    (project / "vision_csim_build.py").write_text(build.replace("STAMP", stamp.group(1)), encoding="utf-8")
    build_script.write_text(f"#!/bin/bash\nset -e\nexec {shlex.quote(sys.executable)} vision_csim_build.py\n", encoding="utf-8")


def compact_fill_buffers(firmware):
    """生成された入力配置の展開を同じ添字計算のループに置き換える。"""
    header = firmware / "nnet_utils" / "nnet_code_gen.h"
    names = []
    with header.open(encoding="utf-8") as stream:
        prefix = stream.read(2048).split("// hls4ml insert code")[0]
        stream.seek(0)
        for line in stream:
            match = re.match(r"class (fill_buffer_\d+) :", line)
            if match:
                names.append(match[1])
    if len(names) != 53 or "// hls4ml insert code" in prefix:
        raise RuntimeError("ResNet-50 の生成バッファ形式が想定と異なります")
    body = """
template <class data_T, typename C> class VisionFillBuffer : public FillConv2DBuffer<data_T, C> {
  public:
    static void fill_buffer(data_T data[C::in_height * C::in_width * C::n_chan],
                            data_T buffer[C::n_pixels][C::filt_height * C::filt_width * C::n_chan],
                            const unsigned partition) {
        static_assert(C::n_pixels == 1, "Only one pixel per partition is supported");
        int oy = partition / C::out_width;
        int ox = partition % C::out_width;
        for (unsigned ky = 0; ky < C::filt_height; ++ky) {
            for (unsigned kx = 0; kx < C::filt_width; ++kx) {
                int iy = oy * C::stride_height + ky - C::pad_top;
                int ix = ox * C::stride_width + kx - C::pad_left;
                for (unsigned c = 0; c < C::n_chan; ++c) {
                    unsigned dst = (ky * C::filt_width + kx) * C::n_chan + c;
                    if (iy >= 0 && iy < (int)C::in_height && ix >= 0 && ix < (int)C::in_width)
                        buffer[0][dst] = data[(iy * C::in_width + ix) * C::n_chan + c];
                    else
                        buffer[0][dst] = 0;
                }
            }
        }
    }
};
"""
    aliases = "\n".join(f"template <class T, typename C> using {name} = VisionFillBuffer<T, C>;" for name in names)
    header.write_text(prefix + body + aliases + "\n} // namespace nnet\n#endif\n", encoding="utf-8")


def split_simulation_layers(firmware):
    """演算を複数の翻訳単位に分割して clang の巨大なコード生成を避ける。"""
    path = firmware / "myproject.cpp"
    source = path.read_text(encoding="utf-8")
    marker = "    // hls-fpga-machine-learning insert layers"
    start = source.index(marker)
    first_call = source.index("    nnet::transpose<", start)
    end = source.rindex("\n}")
    declarations = source[start + len(marker):first_call]
    declarations = re.sub(r"^    #pragma HLS.*\n", "", declarations, flags=re.MULTILINE)
    arrays = re.findall(r"^    (\w+_t) (layer\d+_out)\[([^\]]+)\];", declarations, flags=re.MULTILINE)
    aliases = re.findall(r"^    auto& (layer\d+_out) = (layer\d+_out);", declarations, flags=re.MULTILINE)
    if len(arrays) < 100:
        raise RuntimeError("生成された中間配列の形式が想定と異なります")
    lines = [line.strip() for line in source[first_call:end].splitlines() if line.strip()]
    if len(lines) < 100 or any(not line.startswith("nnet::") for line in lines):
        raise RuntimeError("生成された演算呼び出しの形式が想定と異なります")
    weight_definitions = []
    for header in (firmware / "weights").glob("*.h"):
        with header.open(encoding="utf-8") as stream:
            prefix = stream.read(1024)
        match = re.search(r"^([\w:]+) (\w+)\[(\d+)\];", prefix, flags=re.MULTILINE)
        if not match:
            raise RuntimeError(f"重みヘッダーが想定と異なります: {header.name}")
        definition = f"{match[1]} {match[2]}[{match[3]}];"
        weight_definitions.append(definition)
        header.write_text("#pragma once\nextern " + definition + "\n", encoding="utf-8")

    groups = [lines[i:i + 12] for i in range(0, len(lines), 12)]
    shared = ['#pragma once', '#include "myproject.h"', '#include "parameters.h"']
    shared.extend(f"extern {typ} {name}[{size}];" for typ, name, size in arrays)
    shared.extend(f"#define {name} {target}" for name, target in aliases)
    shared.extend(f"void vision_csim_group_{i}(input_t *, result_t *);" for i in range(len(groups)))
    (firmware / "vision_csim_shared.h").write_text("\n".join(shared) + "\n", encoding="utf-8")
    storage = ['#include "vision_csim_shared.h"', *weight_definitions]
    storage.extend(f"{typ} {name}[{size}];" for typ, name, size in arrays)
    (firmware / "vision_csim_storage.cpp").write_text("\n".join(storage) + "\n", encoding="utf-8")
    calls = []
    for i, group in enumerate(groups):
        name = f"vision_csim_group_{i}"
        content = '#include "vision_csim_shared.h"\n'
        content += f"void {name}(input_t *x, result_t *layer176_out) {{\n"
        content += "\n".join("    " + line for line in group) + "\n}\n"
        (firmware / f"vision_csim_group_{i}.cpp").write_text(content, encoding="utf-8")
        calls.append(f"    {name}(x, layer176_out);")
    function_start = source.index("void myproject(")
    main = '#include "vision_csim_shared.h"\n' + source[function_start:start]
    path.write_text(main + "\n".join(calls) + "\n}\n", encoding="utf-8")
