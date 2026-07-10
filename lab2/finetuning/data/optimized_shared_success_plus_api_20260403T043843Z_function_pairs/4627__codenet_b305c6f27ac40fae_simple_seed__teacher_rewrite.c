/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4627
 * Dataset record id: teacher::codenet_b305c6f27ac40fae_simple_seed::grounded_direct_v1
 * sample_id: codenet_b305c6f27ac40fae_simple_seed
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
void simple_seed_transition(const int *V, int n, int *bef, int *now) {
    for (int i = 1; i < n - 1; ++i) {
        int r = V[i];
        for (int z = 0; z <= 20; ++z) {
            int a = r + z;
            if (a >= 0 && a <= 20) {
                now[a] += bef[z];
            }
            int b = z - r;
            if (b >= 0 && b <= 20) {
                now[b] += bef[z];
            }
        }
        for (int k = 0; k <= 20; ++k) {
            bef[k] = now[k];
            now[k] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_transition(const int *V, int n, int *bef, int *now)
{
    int32_t *bef32 = (int32_t *)(void *)bef;
    int32_t *now32 = (int32_t *)(void *)now;

    for (int i = 1; i < n - 1; ++i) {
        int r = V[i];

        if (r >= 0) {
            if (r <= 20) {
                int len = 21 - r;

                int off1 = 0;
                while (off1 < len) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(len - off1));
                    int32_t *dst = now32 + r + off1;
                    const int32_t *src = bef32 + off1;
                    vint32m8_t vdst = __riscv_vle32_v_i32m8(dst, vl);
                    vint32m8_t vsrc = __riscv_vle32_v_i32m8(src, vl);
                    vdst = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m8(dst, vdst, vl);
                    off1 += (int)vl;
                }

                int off2 = 0;
                while (off2 < len) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(len - off2));
                    int32_t *dst = now32 + off2;
                    const int32_t *src = bef32 + r + off2;
                    vint32m8_t vdst = __riscv_vle32_v_i32m8(dst, vl);
                    vint32m8_t vsrc = __riscv_vle32_v_i32m8(src, vl);
                    vdst = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m8(dst, vdst, vl);
                    off2 += (int)vl;
                }
            }
        } else {
            int rp = -r;
            if (rp <= 20) {
                int len = 21 - rp;

                int off1 = 0;
                while (off1 < len) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(len - off1));
                    int32_t *dst = now32 + off1;
                    const int32_t *src = bef32 + rp + off1;
                    vint32m8_t vdst = __riscv_vle32_v_i32m8(dst, vl);
                    vint32m8_t vsrc = __riscv_vle32_v_i32m8(src, vl);
                    vdst = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m8(dst, vdst, vl);
                    off1 += (int)vl;
                }

                int off2 = 0;
                while (off2 < len) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(len - off2));
                    int32_t *dst = now32 + rp + off2;
                    const int32_t *src = bef32 + off2;
                    vint32m8_t vdst = __riscv_vle32_v_i32m8(dst, vl);
                    vint32m8_t vsrc = __riscv_vle32_v_i32m8(src, vl);
                    vdst = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m8(dst, vdst, vl);
                    off2 += (int)vl;
                }
            }
        }

        int k = 0;
        while (k < 21) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(21 - k));
            vint32m8_t vnow = __riscv_vle32_v_i32m8(now32 + k, vl);
            __riscv_vse32_v_i32m8(bef32 + k, vnow, vl);
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(now32 + k, vzero, vl);
            k += (int)vl;
        }
    }
}
