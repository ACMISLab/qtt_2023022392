/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4725
 * Dataset record id: teacher::codenet_b7513c45567ee432_variant_b::grounded_direct_v1
 * sample_id: codenet_b7513c45567ee432_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int partition_matrix_rows_by_threshold(double *matrix, int rows, int cols, double threshold, double *row_balance) {
    if (!matrix || !row_balance || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int total_swaps = 0;

    while (r < rows) {
        int i = 0;
        int j = cols - 1;
        double low_sum = 0.0;
        double high_sum = 0.0;

        while (i <= j) {
            while (i < cols && matrix[r * cols + i] < threshold) {
                low_sum += matrix[r * cols + i];
                i++;
            }

            while (j >= 0 && matrix[r * cols + j] > threshold) {
                high_sum += matrix[r * cols + j];
                j--;
            }

            if (i <= j) {
                double left_val = matrix[r * cols + i];
                double right_val = matrix[r * cols + j];

                if (left_val > right_val) {
                    matrix[r * cols + i] = right_val;
                    matrix[r * cols + j] = left_val;
                    total_swaps++;
                }

                if (matrix[r * cols + i] < threshold) {
                    low_sum += matrix[r * cols + i];
                } else {
                    high_sum += matrix[r * cols + i];
                }

                if (i != j) {
                    if (matrix[r * cols + j] > threshold) {
                        high_sum += matrix[r * cols + j];
                    } else {
                        low_sum += matrix[r * cols + j];
                    }
                }

                i++;
                j--;
            }
        }

        row_balance[r] = low_sum - high_sum;
        r++;
    }

    return total_swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_threshold(double *matrix, int rows, int cols, double threshold, double *row_balance)
{
    if (!matrix || !row_balance || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_swaps = 0;
    const ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(double);
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);

    for (int r = 0; r < rows; ++r) {
        double *row = matrix + (size_t)r * (size_t)cols;
        int i = 0;
        int j = cols - 1;
        double low_sum = 0.0;
        double high_sum = 0.0;

        vfloat64m1_t low_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t high_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        while (i <= j) {
            while (i < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - i));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(row + i, vl);
                vbool64_t cont = __riscv_vmflt_vf_f64m1_b64(v, threshold, vl);
                vbool64_t stop = __riscv_vmnot_m_b64(cont, vl);
                vbool64_t prefix = __riscv_vmsbf_m_b64(stop, vl);
                size_t consumed = __riscv_vcpop_m_b64(prefix, vl);
                if (!consumed) {
                    break;
                }
                vfloat64m1_t v_sel = __riscv_vfmerge_vfm_f64m1(v, 0.0, prefix, vl);
                low_acc = __riscv_vfadd_vv_f64m1(low_acc, v_sel, vl);
                i += (int)consumed;
                if (consumed < vl) {
                    break;
                }
            }

            while (j >= 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)j + 1);
                vfloat64m1_t v = __riscv_vlse64_v_f64m1(row + j, neg_byte_stride, vl);
                vbool64_t cont = __riscv_vmfgt_vf_f64m1_b64(v, threshold, vl);
                vbool64_t stop = __riscv_vmnot_m_b64(cont, vl);
                vbool64_t prefix = __riscv_vmsbf_m_b64(stop, vl);
                size_t consumed = __riscv_vcpop_m_b64(prefix, vl);
                if (!consumed) {
                    break;
                }
                vfloat64m1_t v_sel = __riscv_vfmerge_vfm_f64m1(v, 0.0, prefix, vl);
                high_acc = __riscv_vfadd_vv_f64m1(high_acc, v_sel, vl);
                j -= (int)consumed;
                if (consumed < vl) {
                    break;
                }
            }

            if (i <= j) {
                double left_val = row[i];
                double right_val = row[j];

                if (left_val > right_val) {
                    row[i] = right_val;
                    row[j] = left_val;
                    total_swaps++;
                }

                if (row[i] < threshold) {
                    low_sum += row[i];
                } else {
                    high_sum += row[i];
                }

                if (i != j) {
                    if (row[j] > threshold) {
                        high_sum += row[j];
                    } else {
                        low_sum += row[j];
                    }
                }

                i++;
                j--;
            }
        }

        vfloat64m1_t z = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t low_red = __riscv_vfredosum_vs_f64m1_f64m1(low_acc, z, vlmax);
        vfloat64m1_t high_red = __riscv_vfredosum_vs_f64m1_f64m1(high_acc, z, vlmax);
        double low_scan;
        double high_scan;
        __riscv_vse64_v_f64m1(&low_scan, low_red, 1);
        __riscv_vse64_v_f64m1(&high_scan, high_red, 1);

        row_balance[r] = (low_sum + low_scan) - (high_sum + high_scan);
    }

    return total_swaps;
}
