/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2544
 * Dataset record id: teacher::codenet_5bce35ce8f3298e7_variant_a::grounded_direct_v1
 * sample_id: codenet_5bce35ce8f3298e7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int best_strided_combination_sum(const int *data, int n, int step, int pick, int target, int *best_sum) {
    int depth = 0;
    int running = 0;
    int valid_count = 0;
    int best = 0;
    int has_best = 0;
    int index_stack[32];
    int next_stack[33];

    if (best_sum) {
        *best_sum = 0;
    }
    if (!data || !best_sum || n <= 0 || step <= 0 || pick <= 0 || pick > n || pick > 32) {
        return 0;
    }

    next_stack[0] = 0;

    while (depth >= 0) {
        if (depth == pick) {
            if (running <= target) {
                if (!has_best || running > best) {
                    best = running;
                    has_best = 1;
                }
                valid_count++;
            }
            depth--;
            if (depth >= 0) {
                running -= data[index_stack[depth] * step];
            }
            continue;
        }

        {
            int min_index = (depth == 0) ? 0 : (index_stack[depth - 1] + 1);
            int max_index = n - (pick - depth);

            if (next_stack[depth] < min_index) {
                next_stack[depth] = min_index;
            }

            if (next_stack[depth] > max_index) {
                next_stack[depth] = 0;
                depth--;
                if (depth >= 0) {
                    running -= data[index_stack[depth] * step];
                }
                continue;
            }
        }

        index_stack[depth] = next_stack[depth];
        next_stack[depth] += 1;
        running += data[index_stack[depth] * step];

        depth++;
        if (depth <= pick) {
            next_stack[depth] = index_stack[depth - 1] + 1;
        }
    }

    *best_sum = has_best ? best : 0;
    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_strided_combination_sum(const int *data, int n, int step, int pick, int target, int *best_sum)
{
    int depth = 0;
    int running = 0;
    int valid_count = 0;
    int best = 0;
    int has_best = 0;
    int index_stack[32];
    int next_stack[33];

    if (best_sum) {
        *best_sum = 0;
    }
    if (!data || !best_sum || n <= 0 || step <= 0 || pick <= 0 || pick > n || pick > 32) {
        return 0;
    }

    {
        int gathered[ n ];
        ptrdiff_t elem_stride = (ptrdiff_t)step;
        ptrdiff_t byte_stride = elem_stride * (ptrdiff_t)sizeof(int);
        size_t i = 0;
        size_t n_s = (size_t)n;
        while (i < n_s) {
            size_t vl = __riscv_vsetvl_e32m4(n_s - i);
            const int *src = data + (ptrdiff_t)i * elem_stride;
            vint32m4_t vs = __riscv_vlse32_v_i32m4((const int32_t *)src, byte_stride, vl);
            __riscv_vse32_v_i32m4((int32_t *)(gathered + i), vs, vl);
            i += vl;
        }

        next_stack[0] = 0;

        while (depth >= 0) {
            if (depth == pick) {
                if (running <= target) {
                    if (!has_best || running > best) {
                        best = running;
                        has_best = 1;
                    }
                    valid_count++;
                }
                depth--;
                if (depth >= 0) {
                    running -= gathered[index_stack[depth]];
                }
                continue;
            }

            {
                int min_index = (depth == 0) ? 0 : (index_stack[depth - 1] + 1);
                int max_index = n - (pick - depth);

                if (next_stack[depth] < min_index) {
                    next_stack[depth] = min_index;
                }

                if (next_stack[depth] > max_index) {
                    next_stack[depth] = 0;
                    depth--;
                    if (depth >= 0) {
                        running -= gathered[index_stack[depth]];
                    }
                    continue;
                }
            }

            index_stack[depth] = next_stack[depth];
            next_stack[depth] += 1;
            running += gathered[index_stack[depth]];

            depth++;
            if (depth <= pick) {
                next_stack[depth] = index_stack[depth - 1] + 1;
            }
        }
    }

    *best_sum = has_best ? best : 0;
    return valid_count;
}
