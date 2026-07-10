/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0803
 * Dataset record id: teacher::codenet_112a16e9bbff7a08_simple_seed::grounded_direct_v1
 * sample_id: codenet_112a16e9bbff7a08_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void count_paths(int h, int w, const int mas[h][w], int cnted[h][w]) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            if (!mas[i][j]) {
                cnted[i][j] = 0;
            } else if (i == 0 && j == 0) {
                cnted[i][j] = 1;
            } else {
                int from_up = (i > 0) ? cnted[i - 1][j] : 0;
                int from_left = (j > 0) ? cnted[i][j - 1] : 0;
                cnted[i][j] = from_up + from_left;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_paths(int h, int w, const int mas[h][w], int cnted[h][w])
{
    for (int i = 0; i < h; i++) {
        int j = 0;
        while (j < w) {
            if (mas[i][j] == 0) {
                cnted[i][j] = 0;
                j++;
                continue;
            }

            int l = j;
            while (j < w && mas[i][j] != 0) j++;
            int r = j;

            if (i == 0) {
                int col = l;
                if (l == 0) {
                    while (col < r) {
                        unsigned long vl = (unsigned long)__riscv_vsetvl_e32m4((unsigned long)(r - col));
                        vint32m4_t v1 = __riscv_vmv_v_x_i32m4(1, vl);
                        __riscv_vse32_v_i32m4(&cnted[i][col], v1, vl);
                        col += (int)vl;
                    }
                } else {
                    while (col < r) {
                        unsigned long vl = (unsigned long)__riscv_vsetvl_e32m4((unsigned long)(r - col));
                        vint32m4_t v0 = __riscv_vmv_v_x_i32m4(0, vl);
                        __riscv_vse32_v_i32m4(&cnted[i][col], v0, vl);
                        col += (int)vl;
                    }
                }
                continue;
            }

            {
                int col = l;
                while (col < r) {
                    unsigned long vl = (unsigned long)__riscv_vsetvl_e32m4((unsigned long)(r - col));
                    vint32m4_t vup = __riscv_vle32_v_i32m4(&cnted[i - 1][col], vl);
                    __riscv_vse32_v_i32m4(&cnted[i][col], vup, vl);
                    col += (int)vl;
                }
            }

            int n = r - l;
            for (int step = 1; step < n; step <<= 1) {
                int start = l + step;
                int end = r;
                while (end > start) {
                    unsigned long vl = (unsigned long)__riscv_vsetvl_e32m4((unsigned long)(end - start));
                    int col = end - (int)vl;

                    vint32m4_t a = __riscv_vle32_v_i32m4(&cnted[i][col], vl);
                    vint32m4_t b = __riscv_vle32_v_i32m4(&cnted[i][col - step], vl);
                    vint32m4_t s = __riscv_vadd_vv_i32m4(a, b, vl);
                    __riscv_vse32_v_i32m4(&cnted[i][col], s, vl);

                    end = col;
                }
            }
        }
    }
}
