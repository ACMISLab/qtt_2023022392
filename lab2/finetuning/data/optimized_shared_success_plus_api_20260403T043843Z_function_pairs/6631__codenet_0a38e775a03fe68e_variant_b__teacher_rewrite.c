/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6631
 * Dataset record id: teacher::codenet_0a38e775a03fe68e_variant_b::grounded_direct_v1
 * sample_id: codenet_0a38e775a03fe68e_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stabilize_block_mask(int rows, int cols,
                         const int input[rows][cols],
                         int output[rows][cols],
                         int scratch[rows][cols],
                         int threshold,
                         int max_rounds)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            output[r][c] = input[r][c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 1;
    }

    int round = 0;
    int (*cur)[cols] = output;
    int (*next)[cols] = scratch;

    while (round < max_rounds) {
        int changed = 0;

        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                next[r][c] = cur[r][c];
                c++;
            }
            r++;
        }

        r = 1;
        while (r < rows - 1) {
            int c = 1;
            while (c < cols - 1) {
                int sum = cur[r - 1][c - 1] + cur[r - 1][c] + cur[r - 1][c + 1]
                        + cur[r][c - 1]     + cur[r][c]     + cur[r][c + 1]
                        + cur[r + 1][c - 1] + cur[r + 1][c] + cur[r + 1][c + 1];
                int updated = (sum >= threshold) ? 1 : 0;
                if (updated != cur[r][c]) {
                    changed = 1;
                    next[r][c] = updated;
                }
                c++;
            }
            r++;
        }

        if (!changed) {
            if (cur != output) {
                r = 0;
                while (r < rows) {
                    int c = 0;
                    while (c < cols) {
                        output[r][c] = cur[r][c];
                        c++;
                    }
                    r++;
                }
            }
            return 1;
        }

        {
            int (*tmp)[cols] = cur;
            cur = next;
            next = tmp;
        }
        round++;
    }

    if (cur != output) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                output[r][c] = cur[r][c];
                c++;
            }
            r++;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_block_mask(int rows, int cols, const int input[rows][cols], int output[rows][cols], int scratch[rows][cols], int threshold, int max_rounds)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(&input[r][c], vl);
            __riscv_vse32_v_i32m1(&output[r][c], v, vl);
            c += (int)vl;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 1;
    }

    int round = 0;
    int (*cur)[cols] = output;
    int (*next)[cols] = scratch;

    while (round < max_rounds) {
        int changed = 0;

        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(&cur[r][c], vl);
                __riscv_vse32_v_i32m1(&next[r][c], v, vl);
                c += (int)vl;
            }
            r++;
        }

        r = 1;
        while (r < rows - 1) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t a0 = __riscv_vle32_v_i32m1(&cur[r - 1][c - 1], vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1(&cur[r - 1][c], vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1(&cur[r - 1][c + 1], vl);
                vint32m1_t b0 = __riscv_vle32_v_i32m1(&cur[r][c - 1], vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(&cur[r][c], vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(&cur[r][c + 1], vl);
                vint32m1_t c0 = __riscv_vle32_v_i32m1(&cur[r + 1][c - 1], vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(&cur[r + 1][c], vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(&cur[r + 1][c + 1], vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

                vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(sum, threshold, vl);
                vint32m1_t updated = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, ge, vl);
                __riscv_vse32_v_i32m1(&next[r][c], updated, vl);

                vbool32_t diff = __riscv_vmsne_vv_i32m1_b32(updated, b1, vl);
                if (!changed) {
                    changed = (__riscv_vcpop_m_b32(diff, vl) != 0);
                }

                c += (int)vl;
            }
            r++;
        }

        if (!changed) {
            if (cur != output) {
                r = 0;
                while (r < rows) {
                    int c = 0;
                    while (c < cols) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                        vint32m1_t v = __riscv_vle32_v_i32m1(&cur[r][c], vl);
                        __riscv_vse32_v_i32m1(&output[r][c], v, vl);
                        c += (int)vl;
                    }
                    r++;
                }
            }
            return 1;
        }

        {
            int (*tmp)[cols] = cur;
            cur = next;
            next = tmp;
        }
        round++;
    }

    if (cur != output) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(&cur[r][c], vl);
                __riscv_vse32_v_i32m1(&output[r][c], v, vl);
                c += (int)vl;
            }
            r++;
        }
    }

    return 0;
}
