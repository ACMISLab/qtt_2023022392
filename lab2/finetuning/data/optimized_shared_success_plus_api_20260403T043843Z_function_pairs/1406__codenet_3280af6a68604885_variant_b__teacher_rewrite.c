/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1406
 * Dataset record id: teacher::codenet_3280af6a68604885_variant_b::grounded_direct_v1
 * sample_id: codenet_3280af6a68604885_variant_b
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
void reorder_matrix_rows_by_stencil(float *matrix, int rows, int cols, float *row_energy, int *row_id, float *row_tmp) {
    if (!matrix || !row_energy || !row_id || !row_tmp || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            float center = matrix[idx];
            float up = (r > 0) ? matrix[idx - cols] : center;
            float down = (r + 1 < rows) ? matrix[idx + cols] : center;
            float left = (c > 0) ? matrix[idx - 1] : center;
            float right = (c + 1 < cols) ? matrix[idx + 1] : center;
            acc += 0.5f * center + 0.125f * (up + down + left + right);
        }
        row_energy[r] = acc;
        row_id[r] = r;
    }

    for (int cycle_start = 0; cycle_start < rows - 1; ++cycle_start) {
        float item_energy = row_energy[cycle_start];
        int item_id = row_id[cycle_start];
        for (int c = 0; c < cols; ++c) {
            row_tmp[c] = matrix[cycle_start * cols + c];
        }

        int pos = cycle_start;
        for (int i = cycle_start + 1; i < rows; ++i) {
            if (row_energy[i] < item_energy ||
                (row_energy[i] == item_energy && row_id[i] < item_id)) {
                ++pos;
            }
        }

        if (pos == cycle_start) {
            continue;
        }

        while (pos != cycle_start) {
            for (int c = 0; c < cols; ++c) {
                int k = pos * cols + c;
                float displaced = matrix[k];
                matrix[k] = row_tmp[c];
                row_tmp[c] = displaced;
            }

            float displaced_energy = row_energy[pos];
            row_energy[pos] = item_energy;
            item_energy = displaced_energy;

            int displaced_id = row_id[pos];
            row_id[pos] = item_id;
            item_id = displaced_id;

            pos = cycle_start;
            for (int i = cycle_start + 1; i < rows; ++i) {
                if (row_energy[i] < item_energy ||
                    (row_energy[i] == item_energy && row_id[i] < item_id)) {
                    ++pos;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            matrix[cycle_start * cols + c] = row_tmp[c];
        }
        row_energy[cycle_start] = item_energy;
        row_id[cycle_start] = item_id;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_matrix_rows_by_stencil(float *matrix, int rows, int cols, float *row_energy, int *row_id, float *row_tmp)
{
    if (!matrix || !row_energy || !row_id || !row_tmp || rows <= 0 || cols <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        int row_base = r * cols;

        if (cols == 1) {
            float center = matrix[row_base];
            acc += center;
        } else {
            {
                int idx = row_base;
                float center = matrix[idx];
                float up = (r > 0) ? matrix[idx - cols] : center;
                float down = (r + 1 < rows) ? matrix[idx + cols] : center;
                float left = center;
                float right = matrix[idx + 1];
                acc += 0.5f * center + 0.125f * (up + down + left + right);
            }

            if (cols > 2) {
                vfloat32m1_t vacc = vzero;
                for (int c = 1; c < cols - 1; c += (int)vlmax) {
                    int rem = (cols - 1) - c;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    const float *base = matrix + row_base + c;
                    const float *up_base = (r > 0) ? (base - cols) : base;
                    const float *down_base = (r + 1 < rows) ? (base + cols) : base;

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1_m(m, base, vlmax);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1_m(m, up_base, vlmax);
                    vfloat32m1_t vdown = __riscv_vle32_v_f32m1_m(m, down_base, vlmax);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1_m(m, base - 1, vlmax);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1_m(m, base + 1, vlmax);

                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vup, vdown, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vlmax);

                    vfloat32m1_t vcontrib = __riscv_vfmul_vf_f32m1(vcenter, 0.5f, vlmax);
                    vcontrib = __riscv_vfadd_vv_f32m1(
                        vcontrib, __riscv_vfmul_vf_f32m1(vsum, 0.125f, vlmax), vlmax);

                    vcontrib = __riscv_vmerge_vvm_f32m1(vzero, vcontrib, m, vlmax);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vcontrib, vlmax);
                }

                vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                acc += __riscv_vfmv_f_s_f32m1_f32(vred);
            }

            {
                int idx = row_base + (cols - 1);
                float center = matrix[idx];
                float up = (r > 0) ? matrix[idx - cols] : center;
                float down = (r + 1 < rows) ? matrix[idx + cols] : center;
                float left = matrix[idx - 1];
                float right = center;
                acc += 0.5f * center + 0.125f * (up + down + left + right);
            }
        }

        row_energy[r] = acc;
        row_id[r] = r;
    }

    for (int cycle_start = 0; cycle_start < rows - 1; ++cycle_start) {
        float item_energy = row_energy[cycle_start];
        int item_id = row_id[cycle_start];

        {
            int c = 0;
            float *src = matrix + cycle_start * cols;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + c, vl);
                __riscv_vse32_v_f32m1(row_tmp + c, v, vl);
                c += (int)vl;
            }
        }

        int pos = cycle_start;
        for (int i = cycle_start + 1; i < rows; ++i) {
            if (row_energy[i] < item_energy ||
                (row_energy[i] == item_energy && row_id[i] < item_id)) {
                ++pos;
            }
        }

        if (pos == cycle_start) {
            continue;
        }

        while (pos != cycle_start) {
            {
                int c = 0;
                float *dst = matrix + pos * cols;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vfloat32m1_t va = __riscv_vle32_v_f32m1(row_tmp + c, vl);
                    vfloat32m1_t vb = __riscv_vle32_v_f32m1(dst + c, vl);
                    __riscv_vse32_v_f32m1(dst + c, va, vl);
                    __riscv_vse32_v_f32m1(row_tmp + c, vb, vl);
                    c += (int)vl;
                }
            }

            float displaced_energy = row_energy[pos];
            row_energy[pos] = item_energy;
            item_energy = displaced_energy;

            int displaced_id = row_id[pos];
            row_id[pos] = item_id;
            item_id = displaced_id;

            pos = cycle_start;
            for (int i = cycle_start + 1; i < rows; ++i) {
                if (row_energy[i] < item_energy ||
                    (row_energy[i] == item_energy && row_id[i] < item_id)) {
                    ++pos;
                }
            }
        }

        {
            int c = 0;
            float *dst = matrix + cycle_start * cols;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row_tmp + c, vl);
                __riscv_vse32_v_f32m1(dst + c, v, vl);
                c += (int)vl;
            }
        }

        row_energy[cycle_start] = item_energy;
        row_id[cycle_start] = item_id;
    }
}
