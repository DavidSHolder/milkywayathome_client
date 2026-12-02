# Converts an OpenCL .cl source file into a C header containing a
# null-terminated static const char byte array.
# Usage: cmake -DINPUT=<in.cl> -DOUTPUT=<out.h> -P EmbedOclKernel.cmake

if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
  message(FATAL_ERROR "EmbedOclKernel.cmake requires -DINPUT=... and -DOUTPUT=...")
endif()

file(READ "${INPUT}" _hex_content HEX)
string(LENGTH "${_hex_content}" _hex_len)

set(_out "/* Auto-generated from ${INPUT} - do not edit. */\n")
string(APPEND _out "#ifndef NBODY_GRAV_KERNEL_SRC_H\n")
string(APPEND _out "#define NBODY_GRAV_KERNEL_SRC_H\n\n")
string(APPEND _out "static const char g_nbOclKernelSrc[] = {\n")

# Convert hex pairs into comma-separated 0xNN literals, 16 bytes per line
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, " _bytes "${_hex_content}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f], ){16})" "    \\1\n" _lines "${_bytes}")
string(APPEND _out "${_lines}\n    0x00\n};\n\n")
string(APPEND _out "#endif /* NBODY_GRAV_KERNEL_SRC_H */\n")

file(WRITE "${OUTPUT}" "${_out}")
