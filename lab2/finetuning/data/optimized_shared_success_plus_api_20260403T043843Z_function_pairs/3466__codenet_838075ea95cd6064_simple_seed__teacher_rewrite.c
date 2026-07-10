/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3466
 * Dataset record id: teacher::codenet_838075ea95cd6064_simple_seed::grounded_direct_v1
 * sample_id: codenet_838075ea95cd6064_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void compact_stage_columns(int *stage, int H, int W) {
    int j = 0;
    while (j < W) {
        int write = 0;
        int i = 0;
        while (i < H) {
            int idx = i * W + j;
            int v = stage[idx];
            if (v != 0) {
                int widx = write * W + j;
                stage[widx] = v;
                if (widx != idx) {
                    stage[idx] = 0;
                }
                write++;
            }
            i++;
        }
        j++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_stage_columns(int *stage, int H, int W)
{
    if (H <= 0 || W <= 0) {
        return;
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < W; ++j) {
        int write = 0;

        for (int i = 0; i < H; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
            const int32_t *src = (const int32_t *)(stage + (ptrdiff_t)i * W + j);
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, row_stride_bytes, vl);

            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(m_nz, vl);
            if (cnt) {
                vint32m1_t vc = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
                size_t vl_out = __riscv_vsetvl_e32m1(cnt);
                int32_t *dst = (int32_t *)(stage + (ptrdiff_t)write * W + j);
                __riscv_vsse32_v_i32m1(dst, row_stride_bytes, vc, vl_out);
                write += (int)cnt;
            }

            i += (int)vl;
        }

        for (int i = write; i < H; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *dst = (int32_t *)(stage + (ptrdiff_t)i * W + j);
            __riscv_vsse32_v_i32m1(dst, row_stride_bytes, vz, vl);
            i += (int)vl;
        }
    }
}
