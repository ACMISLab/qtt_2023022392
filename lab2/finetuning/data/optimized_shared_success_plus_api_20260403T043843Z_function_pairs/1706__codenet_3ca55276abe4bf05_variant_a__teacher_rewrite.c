/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1706
 * Dataset record id: teacher::codenet_3ca55276abe4bf05_variant_a::grounded_direct_v1
 * sample_id: codenet_3ca55276abe4bf05_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int select_nearest_strided_row(const float *W, const float *x, const float *row_bias, float *D,
                               int num_rows, int num_features, int row_stride, float early_stop) {
    int best_index = -1;
    float best_value = 0.0f;

    for (int j = 0; j < num_rows; ++j) {
        const float *row = W + j * row_stride;
        float acc = row_bias ? row_bias[j] : 0.0f;

        for (int k = 0; k < num_features; ++k) {
            float diff = row[k] - x[k];
            acc += diff * diff;

            if ((k & 3) == 3 && best_index >= 0 && acc > early_stop && acc > best_value) {
                break;
            }
        }

        D[j] = acc;

        if (best_index < 0 || acc < best_value || (acc == best_value && j < best_index)) {
            best_value = acc;
            best_index = j;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_nearest_strided_row(const float *W, const float *x, const float *row_bias, float *D, int num_rows, int num_features, int row_stride, float early_stop)
{
    int best_index = -1;
    float best_value = 0.0f;
    const size_t vl4 = __riscv_vsetvl_e32m1((size_t)4);

    for (int j = 0; j < num_rows; ++j) {
        const float *row = W + j * row_stride;
        float acc = row_bias ? row_bias[j] : 0.0f;

        int k = 0;
        int stopped = 0;
        for (; k + 3 < num_features; k += 4) {
            vfloat32m1_t vrow = __riscv_vle32_v_f32m1(row + k, vl4);
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + k, vl4);
            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vrow, vx, vl4);
            vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl4);

            vfloat32m1_t vtmp = __riscv_vfadd_vv_f32m1(vsq, __riscv_vslidedown_vx_f32m1(vsq, 1, vl4), vl4);
            vtmp = __riscv_vfadd_vv_f32m1(vtmp, __riscv_vslidedown_vx_f32m1(vtmp, 2, vl4), vl4);
            acc += __riscv_vfmv_f_s_f32m1_f32(vtmp);

            if (best_index >= 0 && acc > early_stop && acc > best_value) {
                stopped = 1;
                break;
            }
        }

        if (!stopped) {
            for (; k < num_features; ++k) {
                float diff = row[k] - x[k];
                acc += diff * diff;
            }
        }

        D[j] = acc;

        if (best_index < 0 || acc < best_value || (acc == best_value && j < best_index)) {
            best_value = acc;
            best_index = j;
        }
    }

    return best_index;
}
