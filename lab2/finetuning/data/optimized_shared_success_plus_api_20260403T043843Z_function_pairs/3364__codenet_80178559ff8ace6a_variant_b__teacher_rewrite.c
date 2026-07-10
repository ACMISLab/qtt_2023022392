/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3364
 * Dataset record id: teacher::codenet_80178559ff8ace6a_variant_b::grounded_direct_v1
 * sample_id: codenet_80178559ff8ace6a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int matrix_block_neighbor_signature(const int *matrix, int rows, int cols, char *out, int out_cap)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || out_cap < 2) {
        return -1;
    }

    long long acc = 0;
    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int r_end = br + 2 < rows ? br + 2 : rows;
            int c_end = bc + 2 < cols ? bc + 2 : cols;

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    int center = matrix[idx];
                    int neigh = center;

                    if (r > 0) neigh += matrix[idx - cols];
                    if (r + 1 < rows) neigh += matrix[idx + cols];
                    if (c > 0) neigh += matrix[idx - 1];
                    if (c + 1 < cols) neigh += matrix[idx + 1];

                    if (((r + c) & 1) == 0) {
                        acc += (long long)neigh * (long long)(center - neigh);
                    } else {
                        acc -= (long long)neigh * (long long)(center + 1);
                    }
                }
            }
        }
    }

    unsigned long long wrapped = (unsigned long long)acc;
    char rev[32];
    int len = 0;

    if (wrapped == 0ULL) {
        rev[len++] = '0';
    } else {
        while (wrapped > 0ULL && len < (int)sizeof(rev)) {
            unsigned long long q = wrapped / 10ULL;
            unsigned digit = (unsigned)(wrapped - q * 10ULL);
            rev[len++] = (char)('0' + digit);
            wrapped = q;
        }
    }

    if (len + 1 > out_cap) {
        return -2;
    }

    for (int i = 0; i < len; ++i) {
        out[i] = rev[len - 1 - i];
    }
    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_neighbor_signature(const int *matrix, int rows, int cols, char *out, int out_cap)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || out_cap < 2) {
        return -1;
    }

    long long acc = 0;
    if (rows < 3 || cols < 3) {
        for (int br = 0; br < rows; br += 2) {
            for (int bc = 0; bc < cols; bc += 2) {
                int r_end = br + 2 < rows ? br + 2 : rows;
                int c_end = bc + 2 < cols ? bc + 2 : cols;

                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int idx = base + c;
                        int center = matrix[idx];
                        int neigh = center;

                        if (r > 0) neigh += matrix[idx - cols];
                        if (r + 1 < rows) neigh += matrix[idx + cols];
                        if (c > 0) neigh += matrix[idx - 1];
                        if (c + 1 < cols) neigh += matrix[idx + 1];

                        if (((r + c) & 1) == 0) {
                            acc += (long long)neigh * (long long)(center - neigh);
                        } else {
                            acc -= (long long)neigh * (long long)(center + 1);
                        }
                    }
                }
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            int idx = c;
            int center = matrix[idx];
            int neigh = center;
            neigh += matrix[idx + cols];
            if (c > 0) neigh += matrix[idx - 1];
            if (c + 1 < cols) neigh += matrix[idx + 1];
            if ((c & 1) == 0) {
                acc += (long long)neigh * (long long)(center - neigh);
            } else {
                acc -= (long long)neigh * (long long)(center + 1);
            }
        }

        int r_last = rows - 1;
        int base_last = r_last * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base_last + c;
            int center = matrix[idx];
            int neigh = center;
            neigh += matrix[idx - cols];
            if (c > 0) neigh += matrix[idx - 1];
            if (c + 1 < cols) neigh += matrix[idx + 1];
            if (((r_last + c) & 1) == 0) {
                acc += (long long)neigh * (long long)(center - neigh);
            } else {
                acc -= (long long)neigh * (long long)(center + 1);
            }
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int c0 = 0;
            int idx0 = base + c0;
            int center0 = matrix[idx0];
            int neigh0 = center0;
            neigh0 += matrix[idx0 - cols];
            neigh0 += matrix[idx0 + cols];
            neigh0 += matrix[idx0 + 1];
            if ((r & 1) == 0) {
                acc += (long long)neigh0 * (long long)(center0 - neigh0);
            } else {
                acc -= (long long)neigh0 * (long long)(center0 + 1);
            }

            int c1 = cols - 1;
            int idx1 = base + c1;
            int center1 = matrix[idx1];
            int neigh1 = center1;
            neigh1 += matrix[idx1 - cols];
            neigh1 += matrix[idx1 + cols];
            neigh1 += matrix[idx1 - 1];
            if (((r + c1) & 1) == 0) {
                acc += (long long)neigh1 * (long long)(center1 - neigh1);
            } else {
                acc -= (long long)neigh1 * (long long)(center1 + 1);
            }
        }

        size_t vlmax = __riscv_vsetvl_e64m8((size_t)-1);
        vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));
                const int32_t *p = (const int32_t *)(matrix + base + c);

                vint32m4_t v_center = __riscv_vle32_v_i32m4(p, vl);
                vint32m4_t v_up = __riscv_vle32_v_i32m4(p - cols, vl);
                vint32m4_t v_down = __riscv_vle32_v_i32m4(p + cols, vl);
                vint32m4_t v_left = __riscv_vle32_v_i32m4(p - 1, vl);
                vint32m4_t v_right = __riscv_vle32_v_i32m4(p + 1, vl);

                vint32m4_t v_neigh = __riscv_vadd_vv_i32m4(v_center, v_up, vl);
                v_neigh = __riscv_vadd_vv_i32m4(v_neigh, v_down, vl);
                v_neigh = __riscv_vadd_vv_i32m4(v_neigh, v_left, vl);
                v_neigh = __riscv_vadd_vv_i32m4(v_neigh, v_right, vl);

                vint32m4_t v_diff = __riscv_vsub_vv_i32m4(v_center, v_neigh, vl);
                vint32m4_t v_center1 = __riscv_vadd_vx_i32m4(v_center, 1, vl);

                __riscv_vsetvl_e64m8(vl);
                vint64m8_t vterm_even = __riscv_vwmul_vv_i64m8(v_neigh, v_diff, vl);
                vint64m8_t vterm_odd = __riscv_vwmul_vv_i64m8(v_neigh, v_center1, vl);
                vterm_odd = __riscv_vneg_v_i64m8(vterm_odd, vl);

                __riscv_vsetvl_e32m4(vl);
                vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vuint32m4_t vci = __riscv_vadd_vx_u32m4(vid, (unsigned)c, vl);
                vuint32m4_t vpar = __riscv_vand_vx_u32m4(__riscv_vxor_vx_u32m4(vci, (unsigned)r, vl), 1u, vl);
                vbool8_t meven = __riscv_vmseq_vx_u32m4_b8(vpar, 0u, vl);
                vbool8_t modd = __riscv_vmnot_m_b8(meven, vl);

                __riscv_vsetvl_e64m8(vl);
                vacc = __riscv_vadd_vv_i64m8_m(meven, vacc, vterm_even, vl);
                vacc = __riscv_vadd_vv_i64m8_m(modd, vacc, vterm_odd, vl);

                c += (int)vl;
            }
        }

        vlmax = __riscv_vsetvl_e64m8((size_t)-1);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m8_i64m1(vacc, vzero, vlmax);
        long acc_add = 0;
        __riscv_vse64_v_i64m1(&acc_add, vred, 1);
        acc += (long long)acc_add;
    }

    unsigned long long wrapped = (unsigned long long)acc;
    char rev[32];
    int len = 0;

    if (wrapped == 0ULL) {
        rev[len++] = '0';
    } else {
        while (wrapped > 0ULL && len < (int)sizeof(rev)) {
            unsigned long long q = wrapped / 10ULL;
            unsigned digit = (unsigned)(wrapped - q * 10ULL);
            rev[len++] = (char)('0' + digit);
            wrapped = q;
        }
    }

    if (len + 1 > out_cap) {
        return -2;
    }

    for (int i = 0; i < len; ++i) {
        out[i] = rev[len - 1 - i];
    }
    out[len] = '\0';
    return len;
}
