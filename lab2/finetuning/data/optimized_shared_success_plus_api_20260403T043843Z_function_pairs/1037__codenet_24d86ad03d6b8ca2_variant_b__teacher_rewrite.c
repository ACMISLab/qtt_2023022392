/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1037
 * Dataset record id: teacher::codenet_24d86ad03d6b8ca2_variant_b::grounded_direct_v1
 * sample_id: codenet_24d86ad03d6b8ca2_variant_b
 * split: train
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
void rank_matrix_rows_by_local_energy(const int *matrix, int rows, int cols, int stride, int *row_energy, int *row_rank)
{
    for (int r = 0; r < rows; ++r) {
        row_energy[r] = 0;
        row_rank[r] = r;
    }

    for (int r = 1; r + 1 < rows; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;

        int sum = 0;
        for (int c = 1; c + 1 < cols; ++c) {
            int neighborhood =
                up[c - 1] + up[c] + up[c + 1] +
                mid[c - 1] + mid[c] + mid[c + 1] +
                down[c - 1] + down[c] + down[c + 1];
            sum += neighborhood;
        }
        row_energy[r] = sum;
    }

    for (int i = 0; i + 1 < rows; ++i) {
        int best = i;
        for (int j = i + 1; j < rows; ++j) {
            if (row_energy[row_rank[j]] > row_energy[row_rank[best]]) {
                best = j;
            }
        }
        if (best != i) {
            int tmp = row_rank[i];
            row_rank[i] = row_rank[best];
            row_rank[best] = tmp;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rank_matrix_rows_by_local_energy(const int *matrix, int rows, int cols, int stride, int *row_energy, int *row_rank)
{
    for (int r = 0; r < rows; ++r) {
        row_energy[r] = 0;
        row_rank[r] = r;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r + 1 < rows; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;

        vint32m1_t vsum = vzero;
        for (int c = 1; c + 1 < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t up_l = __riscv_vle32_v_i32m1(up + (c - 1), vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(up + c, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(up + (c + 1), vl);

            vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + (c - 1), vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + (c + 1), vl);

            vint32m1_t down_l = __riscv_vle32_v_i32m1(down + (c - 1), vl);
            vint32m1_t down_m = __riscv_vle32_v_i32m1(down + c, vl);
            vint32m1_t down_r = __riscv_vle32_v_i32m1(down + (c + 1), vl);

            vint32m1_t neighborhood = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, up_r, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, mid_l, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, mid_m, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, mid_r, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, down_l, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, down_m, vl);
            neighborhood = __riscv_vadd_vv_i32m1(neighborhood, down_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, neighborhood, vl);

            c += (int)vl;
        }

        vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        row_energy[r] = __riscv_vmv_x_s_i32m1_i32(reduced);
    }

    for (int i = 0; i + 1 < rows; ++i) {
        int best = i;
        for (int j = i + 1; j < rows; ++j) {
            if (row_energy[row_rank[j]] > row_energy[row_rank[best]]) {
                best = j;
            }
        }
        if (best != i) {
            int tmp = row_rank[i];
            row_rank[i] = row_rank[best];
            row_rank[best] = tmp;
        }
    }
}
