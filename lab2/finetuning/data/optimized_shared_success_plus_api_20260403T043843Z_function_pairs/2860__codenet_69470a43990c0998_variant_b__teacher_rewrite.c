/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2860
 * Dataset record id: teacher::codenet_69470a43990c0998_variant_b::grounded_direct_v1
 * sample_id: codenet_69470a43990c0998_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int partition_rows_by_local_contrast(int *mat, int rows, int cols, int left, int right) {
    if (mat == 0 || rows <= 0 || cols <= 0) return left;
    if (left < 0) left = 0;
    if (right >= rows) right = rows - 1;
    if (left >= right) return left;

    int pin = left;
    long long pivot_score = 0;
    int c = 0;
    while (c < cols) {
        int cur = mat[pin * cols + c];
        int prev = (c > 0) ? mat[pin * cols + (c - 1)] : cur;
        int diff = cur - prev;
        pivot_score += (long long)diff * diff;
        c++;
    }

    int i = left;
    int j = right + 1;

    while (1) {
        while (1) {
            i++;
            if (i > right) break;

            long long score_i = 0;
            c = 0;
            while (c < cols) {
                int cur = mat[i * cols + c];
                int prev = (c > 0) ? mat[i * cols + (c - 1)] : cur;
                int diff = cur - prev;
                score_i += (long long)diff * diff;
                c++;
            }
            if (score_i >= pivot_score) break;
        }

        while (1) {
            j--;
            if (j < left) break;

            long long score_j = 0;
            c = 0;
            while (c < cols) {
                int cur = mat[j * cols + c];
                int prev = (c > 0) ? mat[j * cols + (c - 1)] : cur;
                int diff = cur - prev;
                score_j += (long long)diff * diff;
                c++;
            }
            if (score_j <= pivot_score) break;
        }

        if (i >= j) break;

        c = 0;
        while (c < cols) {
            int tmp = mat[i * cols + c];
            mat[i * cols + c] = mat[j * cols + c];
            mat[j * cols + c] = tmp;
            c++;
        }
    }

    c = 0;
    while (c < cols) {
        int tmp = mat[left * cols + c];
        mat[left * cols + c] = mat[j * cols + c];
        mat[j * cols + c] = tmp;
        c++;
    }

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_by_local_contrast(int *mat, int rows, int cols, int left, int right)
{
    if (mat == 0 || rows <= 0 || cols <= 0) return left;
    if (left < 0) left = 0;
    if (right >= rows) right = rows - 1;
    if (left >= right) return left;

    int pin = left;
    long long pivot_score = 0;
    int *rowp = mat + pin * cols;
    size_t vlmax = 0;
    size_t vl64 = 0;
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

    if (cols > 1) {
        vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 1));
        vl64 = __riscv_vsetvl_e64m2(vlmax);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        int c = 1;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vacc = __riscv_vwmacc_vv_i64m2(vacc, vdiff, vdiff, vl);
            c += (int)vl;
        }
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
        pivot_score = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    int i = left;
    int j = right + 1;

    while (1) {
        while (1) {
            i++;
            if (i > right) break;

            long long score_i = 0;
            int *rowi = mat + i * cols;
            if (cols > 1) {
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                int c = 1;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(rowi + c), vl);
                    vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(rowi + c - 1), vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                    vacc = __riscv_vwmacc_vv_i64m2(vacc, vdiff, vdiff, vl);
                    c += (int)vl;
                }
                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
                score_i = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }
            if (score_i >= pivot_score) break;
        }

        while (1) {
            j--;
            if (j < left) break;

            long long score_j = 0;
            int *rowj = mat + j * cols;
            if (cols > 1) {
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                int c = 1;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(rowj + c), vl);
                    vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(rowj + c - 1), vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                    vacc = __riscv_vwmacc_vv_i64m2(vacc, vdiff, vdiff, vl);
                    c += (int)vl;
                }
                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
                score_j = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }
            if (score_j <= pivot_score) break;
        }

        if (i >= j) break;

        int *rowi = mat + i * cols;
        int *rowj = mat + j * cols;
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t vi = __riscv_vle32_v_i32m1((const int32_t *)(rowi + c), vl);
            vint32m1_t vj = __riscv_vle32_v_i32m1((const int32_t *)(rowj + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(rowi + c), vj, vl);
            __riscv_vse32_v_i32m1((int32_t *)(rowj + c), vi, vl);
            c += (int)vl;
        }
    }

    int *rowl = mat + left * cols;
    int *rowj = mat + j * cols;
    int c = 0;
    while (c < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
        vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)(rowl + c), vl);
        vint32m1_t vjv = __riscv_vle32_v_i32m1((const int32_t *)(rowj + c), vl);
        __riscv_vse32_v_i32m1((int32_t *)(rowl + c), vjv, vl);
        __riscv_vse32_v_i32m1((int32_t *)(rowj + c), vlv, vl);
        c += (int)vl;
    }

    return j;
}
