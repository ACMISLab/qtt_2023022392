/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0610
 * Dataset record id: teacher::codenet_1f6b2c20e3bbb47f_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f6b2c20e3bbb47f_variant_b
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
int trimmed_digit_edit_distance(const char *a, const char *b, int *dp, int dp_rows, int dp_cols) {
    int ia = 0;
    int ib = 0;
    int n = 0;
    int m = 0;
    int i = 0;
    int j = 0;

    if (a == 0 || b == 0 || dp == 0 || dp_rows <= 0 || dp_cols <= 0) {
        return -1;
    }

    while (a[ia] != '\0' && a[ia] == '0') {
        ia++;
    }
    while (b[ib] != '\0' && b[ib] == '0') {
        ib++;
    }

    while (a[ia + n] != '\0') {
        n++;
    }
    while (b[ib + m] != '\0') {
        m++;
    }

    if (n + 1 > dp_rows || m + 1 > dp_cols) {
        return -1;
    }

    i = 0;
    while (i <= n) {
        dp[i * dp_cols] = i;
        i++;
    }

    j = 0;
    while (j <= m) {
        dp[j] = j;
        j++;
    }

    i = 1;
    while (i <= n) {
        j = 1;
        while (j <= m) {
            int cost = (a[ia + i - 1] == b[ib + j - 1]) ? 0 : 1;
            int del = dp[(i - 1) * dp_cols + j] + 1;
            int ins = dp[i * dp_cols + (j - 1)] + 1;
            int sub = dp[(i - 1) * dp_cols + (j - 1)] + cost;
            int best = del < ins ? del : ins;
            dp[i * dp_cols + j] = sub < best ? sub : best;
            j++;
        }
        i++;
    }

    return dp[n * dp_cols + m];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trimmed_digit_edit_distance(const char *a, const char *b, int *dp, int dp_rows,
                                int dp_cols)
{
    int ia = 0;
    int ib = 0;
    int n = 0;
    int m = 0;

    if (a == 0 || b == 0 || dp == 0 || dp_rows <= 0 || dp_cols <= 0) {
        return -1;
    }

    while (a[ia] != '\0' && a[ia] == '0') {
        ia++;
    }
    while (b[ib] != '\0' && b[ib] == '0') {
        ib++;
    }

    while (a[ia + n] != '\0') {
        n++;
    }
    while (b[ib + m] != '\0') {
        m++;
    }

    if (n + 1 > dp_rows || m + 1 > dp_cols) {
        return -1;
    }

    for (int i = 0; i <= n; ++i) {
        dp[i * dp_cols] = i;
    }

    int j = 0;
    while (j <= m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m + 1 - j));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        __riscv_vse32_v_u32m1((uint32_t *)dp + j, vj, vl);
        j += (int)vl;
    }

    const ptrdiff_t diag_stride = (ptrdiff_t)(dp_cols - 1) * (ptrdiff_t)sizeof(int);

    for (int d = 2; d <= n + m; ++d) {
        int i_start = d - m;
        if (i_start < 1) {
            i_start = 1;
        }
        int i_end = d - 1;
        if (i_end > n) {
            i_end = n;
        }
        int diag_len = i_end - i_start + 1;
        if (diag_len <= 0) {
            continue;
        }

        int i = i_start;
        int jj = d - i_start;
        while (diag_len > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)diag_len);

            int *dst = dp + i * dp_cols + jj;
            const int *del_base = dp + (i - 1) * dp_cols + jj;
            const int *ins_base = dp + i * dp_cols + (jj - 1);
            const int *sub_base = dp + (i - 1) * dp_cols + (jj - 1);

            vint32m4_t vdel = __riscv_vlse32_v_i32m4(del_base, diag_stride, vl);
            vdel = __riscv_vadd_vx_i32m4(vdel, 1, vl);

            vint32m4_t vins = __riscv_vlse32_v_i32m4(ins_base, diag_stride, vl);
            vins = __riscv_vadd_vx_i32m4(vins, 1, vl);

            vint32m4_t vsub = __riscv_vlse32_v_i32m4(sub_base, diag_stride, vl);

            const uint8_t *ap = (const uint8_t *)(a + ia + i - 1);
            const uint8_t *bp = (const uint8_t *)(b + ib + jj - 1);

            vuint8m1_t va = __riscv_vle8_v_u8m1(ap, vl);
            vuint8m1_t vb = __riscv_vlse8_v_u8m1(bp, -1, vl);
            vbool8_t meq = __riscv_vmseq_vv_u8m1_b8(va, vb, vl);

            vint32m4_t vcost = __riscv_vmv_v_x_i32m4(1, vl);
            vcost = __riscv_vsub_vx_i32m4_m(meq, vcost, 1, vl);
            vsub = __riscv_vadd_vv_i32m4(vsub, vcost, vl);

            vint32m4_t vbest = __riscv_vmin_vv_i32m4(vdel, vins, vl);
            vint32m4_t vres = __riscv_vmin_vv_i32m4(vbest, vsub, vl);

            __riscv_vsse32_v_i32m4(dst, diag_stride, vres, vl);

            diag_len -= (int)vl;
            i += (int)vl;
            jj -= (int)vl;
        }
    }

    return dp[n * dp_cols + m];
}
