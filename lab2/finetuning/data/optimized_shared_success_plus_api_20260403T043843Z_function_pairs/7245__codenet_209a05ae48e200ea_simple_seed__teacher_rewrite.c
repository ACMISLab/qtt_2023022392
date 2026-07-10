/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7245
 * Dataset record id: teacher::codenet_209a05ae48e200ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_209a05ae48e200ea_simple_seed
 * split: test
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
void simple_seed_shift_columns(int i, int *restrict d) {
    const int width = 5;
    for (int j = 0; j < width; ++j) {
        int update = 1;
        while (update && d[i * width + j] == 0) {
            update = 0;
            for (int k = i - 1; k >= 0; --k) {
                int v = d[k * width + j];
                d[(k + 1) * width + j] = v;
                update |= (v > 0);
            }
            d[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_shift_columns(int i, int *restrict d)
{
    const int width = 5;

    for (int j = 0; j < width; ++j) {
        int update = 1;
        while (update && d[i * width + j] == 0) {
            update = 0;

            int k = i - 1;
            if (k >= 0) {
                const ptrdiff_t stride_bytes = -(ptrdiff_t)(width * (int)sizeof(int32_t));
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(k + 1));
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (k >= 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(k + 1));
                    const int32_t *src_base = (const int32_t *)(d + k * width + j);
                    int32_t *dst_base = (int32_t *)(d + (k + 1) * width + j);

                    vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_base, stride_bytes, vl);
                    __riscv_vsse32_v_i32m1(dst_base, stride_bytes, vsrc, vl);

                    vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
                    vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, mpos, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, vflag, vl);

                    k -= (int)vl;
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                int32_t total_pos = __riscv_vmv_x_s_i32m1_i32(vred);
                update = (total_pos != 0);
            }

            d[j] = 0;
        }
    }
}
