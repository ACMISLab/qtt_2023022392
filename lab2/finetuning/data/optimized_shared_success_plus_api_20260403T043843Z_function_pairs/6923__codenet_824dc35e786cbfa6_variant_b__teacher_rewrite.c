/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6923
 * Dataset record id: teacher::codenet_824dc35e786cbfa6_variant_b::grounded_direct_v1
 * sample_id: codenet_824dc35e786cbfa6_variant_b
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
void neighborhood_activity_map(const int *matrix, int rows, int cols, int *out_score) {
    if (!matrix || !out_score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : 0;
        int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);

        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : 0;
            int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
            int nonzero_count = 0;
            int local_sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v != 0) {
                        nonzero_count++;
                    }
                    local_sum += v;
                }
            }

            out_score[r * cols + c] = local_sum + nonzero_count * matrix[r * cols + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_activity_map(const int *matrix, int rows, int cols, int *out_score) {
    if (!matrix || !out_score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : 0;
        int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
        int *out_row = out_score + r * cols;

        if (cols == 1) {
            int nonzero_count = 0;
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int v = matrix[rr * cols];
                if (v != 0) {
                    ++nonzero_count;
                }
                local_sum += v;
            }
            out_row[0] = local_sum + nonzero_count * matrix[r * cols];
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            int nonzero_count = 0;
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v != 0) {
                        ++nonzero_count;
                    }
                    local_sum += v;
                }
            }
            out_row[c] = local_sum + nonzero_count * matrix[r * cols + c];
        }

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = matrix + rr * cols;
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);

                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vs, vl);

                    vbool32_t mleft = __riscv_vmsne_vx_i32m1_b32(vleft, 0, vl);
                    vbool32_t mmid = __riscv_vmsne_vx_i32m1_b32(vmid, 0, vl);
                    vbool32_t mright = __riscv_vmsne_vx_i32m1_b32(vright, 0, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, mleft, vl), vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, mmid, vl), vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, mright, vl), vl);
                }

                vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(matrix + r * cols + c), vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vcnt, vcenter, vl), vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);

                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int c0 = cols - 2;
            int c1 = cols - 1;
            int nonzero_count = 0;
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v != 0) {
                        ++nonzero_count;
                    }
                    local_sum += v;
                }
            }
            out_row[c] = local_sum + nonzero_count * matrix[r * cols + c];
        }
    }
}
