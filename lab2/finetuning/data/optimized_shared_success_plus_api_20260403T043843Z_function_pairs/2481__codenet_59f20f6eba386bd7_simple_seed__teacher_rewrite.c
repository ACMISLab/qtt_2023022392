/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2481
 * Dataset record id: teacher::codenet_59f20f6eba386bd7_simple_seed::grounded_direct_v1
 * sample_id: codenet_59f20f6eba386bd7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void compact_fld_rows(int H, int *restrict fld) {
    for (int i = 0; i < 5; ++i) {
        int base = i * H;
        for (int j = 0; j < H; ++j) {
            if (fld[base + j] == -1) {
                int first = -1;
                for (int k = j; k < H; ++k) {
                    int v = fld[base + k];
                    first = (first == -1 && v != -1) ? k : first;
                }
                if (first != -1) {
                    int tmp = fld[base + first];
                    fld[base + first] = fld[base + j];
                    fld[base + j] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_fld_rows(int H, int *restrict fld)
{
    if (H <= 0)
        return;

    const size_t h = (size_t)H;
    for (size_t i = 0; i < 5; ++i) {
        int32_t *row = (int32_t *)fld + i * h;

        size_t w = 0;
        for (size_t j = 0; j < h;) {
            size_t vl = __riscv_vsetvl_e32m1(h - j);
            vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);

            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);
            size_t cnt = __riscv_vcpop_m_b32(keep, vl);
            if (cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
                __riscv_vse32_v_i32m1(row + w, packed, cnt);
                w += cnt;
            }

            j += vl;
        }

        for (; w < h;) {
            size_t vl = __riscv_vsetvl_e32m1(h - w);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(row + w, vneg1, vl);
            w += vl;
        }
    }
}
