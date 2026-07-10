/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5201
 * Dataset record id: teacher::codenet_ce1f42d68528cf08_variant_b::grounded_direct_v1
 * sample_id: codenet_ce1f42d68528cf08_variant_b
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
int matrix_walk_score_depth4(const int *mat, int rows, int cols, int *work0, int *work1) {
    if (!mat || !work0 || !work1 || rows <= 0 || cols <= 0) return 0;

    const int dr[10] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 2};
    const int dc[10] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0};
    const int cap = 2000000000;
    int total = rows * cols;

    for (int idx = 0; idx < total; ++idx) {
        work0[idx] = (mat[idx] != 0) ? 1 : 0;
    }

    int *curr = work0;
    int *next = work1;

    for (int depth = 0; depth < 4; ++depth) {
        for (int idx = 0; idx < total; ++idx) {
            next[idx] = 0;
        }

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int ways = curr[idx];
                if (ways == 0) continue;

                int center = mat[idx];
                for (int k = 0; k < 10; ++k) {
                    int nr = r + dr[k];
                    int nc = c + dc[k];
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        int nidx = nr * cols + nc;
                        if (mat[nidx] <= center + k) {
                            if (next[nidx] > cap - ways) next[nidx] = cap;
                            else next[nidx] += ways;
                        }
                    }
                }
            }
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    long long ret = 0;
    for (int idx = 0; idx < total; ++idx) {
        ret += (long long)curr[idx] * (long long)mat[idx];
    }

    if (ret > 2147483647LL) return 2147483647;
    if (ret < -2147483648LL) return -2147483648LL;
    return (int)ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_walk_score_depth4(const int *mat, int rows, int cols, int *work0, int *work1)
{
    if (!mat || !work0 || !work1 || rows <= 0 || cols <= 0) return 0;

    const int dr[10] = {-1, -1, -1, 0, 0, 0, 1, 1, 1, 2};
    const int dc[10] = {-1, 0, 1, -1, 0, 1, -1, 0, 1, 0};
    const int cap = 2000000000;
    int total = rows * cols;

    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vmat = __riscv_vle32_v_i32m1(mat + idx, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vmat, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        __riscv_vse32_v_i32m1(work0 + idx, vout, vl);
        idx += (int)vl;
    }

    int *curr = work0;
    int *next = work1;

    for (int depth = 0; depth < 4; ++depth) {
        for (int idx = 0; idx < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + idx, vl);
            __riscv_vse32_v_i32m1(next + idx, vcurr, vl);
            idx += (int)vl;
        }

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int ways = curr[idx];
                if (ways == 0) continue;

                int center = mat[idx];
                for (int k = 0; k < 10; ++k) {
                    if (k == 4) continue;
                    int nr = r + dr[k];
                    int nc = c + dc[k];
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        int nidx = nr * cols + nc;
                        if (mat[nidx] <= center + k) {
                            int prev = next[nidx];
                            if (prev > cap - ways) next[nidx] = cap;
                            else next[nidx] = prev + ways;
                        }
                    }
                }
            }
        }

        {
            int *tmp = curr;
            curr = next;
            next = tmp;
        }
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)total);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
    int total_vec = total - (total % (int)vl);
    int idx = 0;
    for (; idx < total_vec; idx += (int)vl) {
        vint32m1_t vcur = __riscv_vle32_v_i32m1(curr + idx, vl);
        vint32m1_t vmat = __riscv_vle32_v_i32m1(mat + idx, vl);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vcur, vmat, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
    }

    vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vrs = __riscv_vredsum_vs_i64m2_i64m1(vacc, vz, vl);
    long long ret = __riscv_vmv_x_s_i64m1_i64(vrs);
    for (; idx < total; ++idx) {
        ret += (long long)curr[idx] * (long long)mat[idx];
    }

    if (ret > 2147483647LL) return 2147483647;
    if (ret < -2147483648LL) return -2147483648LL;
    return (int)ret;
}
