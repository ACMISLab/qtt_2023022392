/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4554
 * Dataset record id: teacher::codenet_aff40151ffb1b50d_variant_b::grounded_direct_v1
 * sample_id: codenet_aff40151ffb1b50d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int relax_grid_until_stable(const float *input, float *output, float *scratch, int rows, int cols, int max_iter, float epsilon)
{
    if (!input || !output || !scratch || rows < 3 || cols < 3 || max_iter <= 0 || epsilon < 0.0f) {
        return 0;
    }

    int total = rows * cols;
    int p = 0;
    while (p < total) {
        output[p] = input[p];
        p++;
    }

    float *curr = output;
    float *next = scratch;
    int iter = 0;
    int stable = 0;

    while (iter < max_iter && !stable) {
        stable = 1;

        int r = 0;
        while (r < rows) {
            int left = r * cols;
            int right = left + cols - 1;
            next[left] = curr[left];
            next[right] = curr[right];
            r++;
        }

        int c = 0;
        while (c < cols) {
            next[c] = curr[c];
            next[(rows - 1) * cols + c] = curr[(rows - 1) * cols + c];
            c++;
        }

        r = 1;
        while (r < rows - 1) {
            c = 1;
            while (c < cols - 1) {
                int idx = r * cols + c;
                float updated = (curr[idx] * 4.0f +
                                 curr[idx - 1] + curr[idx + 1] +
                                 curr[idx - cols] + curr[idx + cols]) * 0.125f;
                next[idx] = updated;

                float diff = updated - curr[idx];
                if (diff < 0.0f) {
                    diff = -diff;
                }
                if (diff > epsilon) {
                    stable = 0;
                }
                c++;
            }
            r++;
        }

        float *tmp = curr;
        curr = next;
        next = tmp;
        iter++;
    }

    if (curr != output) {
        p = 0;
        while (p < total) {
            output[p] = curr[p];
            p++;
        }
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_until_stable(const float *input, float *output, float *scratch, int rows, int cols, int max_iter, float epsilon)
{
    if (!input || !output || !scratch || rows < 3 || cols < 3 || max_iter <= 0 || epsilon < 0.0f) {
        return 0;
    }

    int total = rows * cols;
    int p = 0;
    while (p < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(input + p, vl);
        __riscv_vse32_v_f32m1(output + p, v, vl);
        p += (int)vl;
    }

    float *curr = output;
    float *next = scratch;
    int iter = 0;
    int stable = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (iter < max_iter && !stable) {
        vbool32_t any_unstable = __riscv_vmsne_vx_i32m1_b32(vzero32, 0, vlmax);

        int r = 0;
        while (r < rows) {
            int left = r * cols;
            int right = left + cols - 1;
            next[left] = curr[left];
            next[right] = curr[right];
            r++;
        }

        int c = 0;
        while (c < cols) {
            next[c] = curr[c];
            next[(rows - 1) * cols + c] = curr[(rows - 1) * cols + c];
            c++;
        }

        r = 1;
        while (r < rows - 1) {
            int inner = cols - 2;
            int base = r * cols + 1;
            int off = 0;

            while (off < inner) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(inner - off));
                const float *center_ptr = curr + base + off;

                vfloat32m1_t center = __riscv_vle32_v_f32m1(center_ptr, vl);
                vfloat32m1_t leftv = __riscv_vle32_v_f32m1(center_ptr - 1, vl);
                vfloat32m1_t rightv = __riscv_vle32_v_f32m1(center_ptr + 1, vl);
                vfloat32m1_t upv = __riscv_vle32_v_f32m1(center_ptr - cols, vl);
                vfloat32m1_t downv = __riscv_vle32_v_f32m1(center_ptr + cols, vl);

                vfloat32m1_t acc = __riscv_vfmul_vf_f32m1(center, 4.0f, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, leftv, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, rightv, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, upv, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, downv, vl);

                vfloat32m1_t updated = __riscv_vfmul_vf_f32m1(acc, 0.125f, vl);
                __riscv_vse32_v_f32m1(next + base + off, updated, vl);

                vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(updated, center, vl);
                vfloat32m1_t adiff = __riscv_vfabs_v_f32m1(diff, vl);
                vbool32_t m_unstable = __riscv_vmfgt_vf_f32m1_b32(adiff, epsilon, vl);
                any_unstable = __riscv_vmor_mm_b32(any_unstable, m_unstable, vl);

                off += (int)vl;
            }

            r++;
        }

        stable = (__riscv_vcpop_m_b32(any_unstable, vlmax) == 0);

        float *tmp = curr;
        curr = next;
        next = tmp;
        iter++;
    }

    if (curr != output) {
        p = 0;
        while (p < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(curr + p, vl);
            __riscv_vse32_v_f32m1(output + p, v, vl);
            p += (int)vl;
        }
    }

    return iter;
}
