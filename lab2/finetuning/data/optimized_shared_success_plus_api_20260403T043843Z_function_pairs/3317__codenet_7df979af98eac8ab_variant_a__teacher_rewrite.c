/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3317
 * Dataset record id: teacher::codenet_7df979af98eac8ab_variant_a::grounded_direct_v1
 * sample_id: codenet_7df979af98eac8ab_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int mark_placement_candidates(const int *grid, int n, int row_stride, int block_size, int value, unsigned char *candidate_mask) {
    int valid_count = 0;

    for (int r = 0; r < n; ++r) {
        const int *row_ptr = grid + r * row_stride;
        for (int c = 0; c < n; ++c) {
            int out_idx = r * n + c;

            if (row_ptr[c] != 0) {
                candidate_mask[out_idx] = 0;
                continue;
            }

            int conflict = 0;
            for (int k = 0; k < n; ++k) {
                if (row_ptr[k] == value || grid[k * row_stride + c] == value) {
                    conflict = 1;
                    break;
                }
            }

            if (!conflict) {
                int base_r = (r / block_size) * block_size;
                int base_c = (c / block_size) * block_size;
                for (int rr = 0; rr < block_size && !conflict; ++rr) {
                    const int *sub_row = grid + (base_r + rr) * row_stride + base_c;
                    for (int cc = 0; cc < block_size; ++cc) {
                        if (sub_row[cc] == value) {
                            conflict = 1;
                            break;
                        }
                    }
                }
            }

            candidate_mask[out_idx] = (unsigned char)(conflict ? 0 : 1);
            valid_count += candidate_mask[out_idx];
        }
    }

    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_placement_candidates(const int *grid, int n, int row_stride, int block_size, int value, unsigned char *candidate_mask)
{
    if (n <= 0) {
        return 0;
    }

    const int block_dim = (n + block_size - 1) / block_size;
    int row_has[n];
    int col_has[n];
    int block_has[block_dim * block_dim];

    for (int i = 0; i < n; ++i) {
        row_has[i] = 0;
        col_has[i] = 0;
    }
    for (int i = 0; i < block_dim * block_dim; ++i) {
        block_has[i] = 0;
    }

    for (int r = 0; r < n; ++r) {
        const int *row_ptr = grid + r * row_stride;
        int br = r / block_size;
        for (int c = 0; c < n; ++c) {
            if (row_ptr[c] == value) {
                row_has[r] = 1;
                col_has[c] = 1;
                block_has[br * block_dim + (c / block_size)] = 1;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone_i32 = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vuint8mf4_t vzero_u8 = __riscv_vmv_v_x_u8mf4(0, vlmax);
    const vuint8mf4_t vone_u8 = __riscv_vmv_v_x_u8mf4(1, vlmax);

    for (int r = 0; r < n; ++r) {
        unsigned char *out_row = candidate_mask + r * n;

        if (row_has[r]) {
            for (int c = 0; c < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));
                __riscv_vse8_v_u8mf4(out_row + c, vzero_u8, vl);
                c += (int)vl;
            }
            continue;
        }

        int br = r / block_size;
        int block_conf[n];
        for (int c = 0; c < n; ++c) {
            block_conf[c] = block_has[br * block_dim + (c / block_size)];
        }

        const int *row_ptr = grid + r * row_stride;
        for (int c = 0; c < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));

            vint32m1_t vcell = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
            vbool32_t m_empty = __riscv_vmseq_vx_i32m1_b32(vcell, 0, vl);

            vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(col_has + c), vl);
            vint32m1_t vblk = __riscv_vle32_v_i32m1((const int32_t *)(block_conf + c), vl);
            vint32m1_t vconf = __riscv_vor_vv_i32m1(vcol, vblk, vl);
            vbool32_t m_conflict = __riscv_vmsne_vx_i32m1_b32(vconf, 0, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_empty, __riscv_vmnot_m_b32(m_conflict, vl), vl);

            vuint8mf4_t out = __riscv_vmerge_vvm_u8mf4(vzero_u8, vone_u8, m_ok, vl);
            __riscv_vse8_v_u8mf4(out_row + c, out, vl);

            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero_i32, vone_i32, m_ok, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

            c += (int)vl;
        }
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_i32, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (int)out;
}
