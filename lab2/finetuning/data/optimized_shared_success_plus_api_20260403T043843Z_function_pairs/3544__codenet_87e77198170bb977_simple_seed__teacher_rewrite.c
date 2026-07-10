/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3544
 * Dataset record id: teacher::codenet_87e77198170bb977_simple_seed::grounded_direct_v1
 * sample_id: codenet_87e77198170bb977_simple_seed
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
void apply_move_simple(unsigned char *restrict ma, int pitch, int *restrict nowx, int *restrict nowy, char wc, int wl) {
    int x0 = *nowx;
    int y0 = *nowy;
    int steps = wl > 0 ? wl : 0;
    int dx = (wc == 'E') ? 1 : 0;
    int dy = (wc == 'S') ? -1 : 0;
    steps = ((dx != 0) || (dy != 0)) ? steps : 0;

    for (int i = 0; i < steps; ++i) {
        int x = x0 + dx * (i + 1);
        int y = y0 + dy * (i + 1);
        ma[x * pitch + y] = 0;
    }

    *nowx = x0 + dx * steps;
    *nowy = y0 + dy * steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_move_simple(unsigned char *restrict ma, int pitch, int *restrict nowx, int *restrict nowy, char wc, int wl)
{
    int x0 = *nowx;
    int y0 = *nowy;
    int steps = wl > 0 ? wl : 0;
    int dx = (wc == 'E') ? 1 : 0;
    int dy = (wc == 'S') ? -1 : 0;
    steps = ((dx != 0) || (dy != 0)) ? steps : 0;

    if (steps > 0) {
        if (dy != 0) {
            unsigned char *p = ma + x0 * pitch + (y0 - steps);
            int n = steps;
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)n);
                vuint8m8_t z = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vse8_v_u8m8(p, z, vl);
                p += vl;
                n -= (int)vl;
            }
        } else if (dx != 0) {
            unsigned char *p = ma + (x0 + 1) * pitch + y0;
            int n = steps;

            if (pitch == 1) {
                while (n > 0) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)n);
                    vuint8m8_t z = __riscv_vmv_v_x_u8m8(0, vl);
                    __riscv_vse8_v_u8m8(p, z, vl);
                    p += vl;
                    n -= (int)vl;
                }
            } else {
                while (n > 0) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)n);
                    vuint8m8_t z = __riscv_vmv_v_x_u8m8(0, vl);
                    __riscv_vsse8_v_u8m8(p, pitch, z, vl);
                    p += (long)pitch * (long)vl;
                    n -= (int)vl;
                }
            }
        }
    }

    *nowx = x0 + dx * steps;
    *nowy = y0 + dy * steps;
}
