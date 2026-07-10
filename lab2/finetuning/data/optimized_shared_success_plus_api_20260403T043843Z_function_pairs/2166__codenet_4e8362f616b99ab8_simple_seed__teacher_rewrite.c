/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2166
 * Dataset record id: teacher::codenet_4e8362f616b99ab8_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e8362f616b99ab8_simple_seed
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
void simple_seed_move_ns(int *restrict map, int width, int x, int *restrict y, char dire, int dist) {
    int dy = (dire == 'N') - (dire == 'S');
    if (dy != 0) {
        int base = x * width + *y;
        for (int i = 0; i < dist; ++i) {
            map[base + dy * (i + 1)] = 0;
        }
        *y += dy * dist;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_move_ns(int *restrict map, int width, int x, int *restrict y, char dire, int dist)
{
    int dy = (dire == 'N') - (dire == 'S');
    if (dy != 0) {
        int base = x * width + *y;

        if (dist > 0) {
            int *dst = (dy > 0) ? (map + base + 1) : (map + base - dist);

            int32_t *dst32 = (int32_t *)dst;
            size_t n = (size_t)dist;
            size_t off = 0;
            size_t vlmax = __riscv_vsetvlmax_e32m8();
            vint32m8_t vzero8 = __riscv_vmv_v_x_i32m8(0, vlmax);
            for (; off + vlmax <= n; off += vlmax) {
                __riscv_vse32_v_i32m8(dst32 + off, vzero8, vlmax);
            }
            if (off < n) {
                size_t vl = __riscv_vsetvl_e32m8(n - off);
                vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(dst32 + off, vzero, vl);
            }
        }

        *y += dy * dist;
    }
}
