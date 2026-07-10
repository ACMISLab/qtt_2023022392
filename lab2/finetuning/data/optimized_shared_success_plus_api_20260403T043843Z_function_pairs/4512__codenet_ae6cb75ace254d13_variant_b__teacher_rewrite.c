/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4512
 * Dataset record id: teacher::codenet_ae6cb75ace254d13_variant_b::grounded_direct_v1
 * sample_id: codenet_ae6cb75ace254d13_variant_b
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
long long query_fenwick2d_rect(const long long *tree, int rows, int cols, int top, int left, int bottom, int right) {
    if (!tree || rows <= 0 || cols <= 0) return 0LL;

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;
    if (top > bottom || left > right) return 0LL;

    {
        int stride = cols + 1;
        long long s_br = 0LL, s_tr = 0LL, s_bl = 0LL, s_tl = 0LL;
        int r, c;

        r = bottom + 1;
        while (r > 0) {
            c = right + 1;
            while (c > 0) {
                s_br += tree[r * stride + c];
                c -= (c & -c);
            }
            r -= (r & -r);
        }

        r = top;
        while (r > 0) {
            c = right + 1;
            while (c > 0) {
                s_tr += tree[r * stride + c];
                c -= (c & -c);
            }
            r -= (r & -r);
        }

        r = bottom + 1;
        while (r > 0) {
            c = left;
            while (c > 0) {
                s_bl += tree[r * stride + c];
                c -= (c & -c);
            }
            r -= (r & -r);
        }

        r = top;
        while (r > 0) {
            c = left;
            while (c > 0) {
                s_tl += tree[r * stride + c];
                c -= (c & -c);
            }
            r -= (r & -r);
        }

        return s_br - s_tr - s_bl + s_tl;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long query_fenwick2d_rect(const long long *tree, int rows, int cols, int top, int left, int bottom, int right)
{
    if (!tree || rows <= 0 || cols <= 0) return 0LL;

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;
    if (top > bottom || left > right) return 0LL;

    {
        const int stride = cols + 1;
        const __UINT64_TYPE__ stride_bytes = (__UINT64_TYPE__)stride * (__UINT64_TYPE__)sizeof(long long);

        const size_t vlmax = __riscv_vsetvl_e64m2(8);
        vint64m2_t acc_br = __riscv_vmv_v_x_i64m2((__INT64_TYPE__)0, vlmax);
        vint64m2_t acc_tr = __riscv_vmv_v_x_i64m2((__INT64_TYPE__)0, vlmax);
        vint64m2_t acc_bl = __riscv_vmv_v_x_i64m2((__INT64_TYPE__)0, vlmax);
        vint64m2_t acc_tl = __riscv_vmv_v_x_i64m2((__INT64_TYPE__)0, vlmax);

        __UINT64_TYPE__ idxbuf[8];

        int r;
        int c;

        r = bottom + 1;
        while (r > 0) {
            const __UINT64_TYPE__ row_bytes = (__UINT64_TYPE__)r * stride_bytes;
            c = right + 1;
            while (c > 0) {
                size_t k = 0;
                int cc = c;
                while (cc > 0 && k < vlmax) {
                    idxbuf[k++] = row_bytes + (__UINT64_TYPE__)cc * (__UINT64_TYPE__)sizeof(long long);
                    cc -= (cc & -cc);
                }
                const size_t vl = __riscv_vsetvl_e64m2(k);
                const vuint64m2_t vidx = __riscv_vle64_v_u64m2(idxbuf, vl);
                const vint64m2_t v =
                    __riscv_vluxei64_v_i64m2((const __INT64_TYPE__ *)(const void *)tree, vidx, vl);
                acc_br = __riscv_vadd_vv_i64m2(acc_br, v, vl);
                c = cc;
            }
            r -= (r & -r);
        }

        r = top;
        while (r > 0) {
            const __UINT64_TYPE__ row_bytes = (__UINT64_TYPE__)r * stride_bytes;
            c = right + 1;
            while (c > 0) {
                size_t k = 0;
                int cc = c;
                while (cc > 0 && k < vlmax) {
                    idxbuf[k++] = row_bytes + (__UINT64_TYPE__)cc * (__UINT64_TYPE__)sizeof(long long);
                    cc -= (cc & -cc);
                }
                const size_t vl = __riscv_vsetvl_e64m2(k);
                const vuint64m2_t vidx = __riscv_vle64_v_u64m2(idxbuf, vl);
                const vint64m2_t v =
                    __riscv_vluxei64_v_i64m2((const __INT64_TYPE__ *)(const void *)tree, vidx, vl);
                acc_tr = __riscv_vadd_vv_i64m2(acc_tr, v, vl);
                c = cc;
            }
            r -= (r & -r);
        }

        r = bottom + 1;
        while (r > 0) {
            const __UINT64_TYPE__ row_bytes = (__UINT64_TYPE__)r * stride_bytes;
            c = left;
            while (c > 0) {
                size_t k = 0;
                int cc = c;
                while (cc > 0 && k < vlmax) {
                    idxbuf[k++] = row_bytes + (__UINT64_TYPE__)cc * (__UINT64_TYPE__)sizeof(long long);
                    cc -= (cc & -cc);
                }
                const size_t vl = __riscv_vsetvl_e64m2(k);
                const vuint64m2_t vidx = __riscv_vle64_v_u64m2(idxbuf, vl);
                const vint64m2_t v =
                    __riscv_vluxei64_v_i64m2((const __INT64_TYPE__ *)(const void *)tree, vidx, vl);
                acc_bl = __riscv_vadd_vv_i64m2(acc_bl, v, vl);
                c = cc;
            }
            r -= (r & -r);
        }

        r = top;
        while (r > 0) {
            const __UINT64_TYPE__ row_bytes = (__UINT64_TYPE__)r * stride_bytes;
            c = left;
            while (c > 0) {
                size_t k = 0;
                int cc = c;
                while (cc > 0 && k < vlmax) {
                    idxbuf[k++] = row_bytes + (__UINT64_TYPE__)cc * (__UINT64_TYPE__)sizeof(long long);
                    cc -= (cc & -cc);
                }
                const size_t vl = __riscv_vsetvl_e64m2(k);
                const vuint64m2_t vidx = __riscv_vle64_v_u64m2(idxbuf, vl);
                const vint64m2_t v =
                    __riscv_vluxei64_v_i64m2((const __INT64_TYPE__ *)(const void *)tree, vidx, vl);
                acc_tl = __riscv_vadd_vv_i64m2(acc_tl, v, vl);
                c = cc;
            }
            r -= (r & -r);
        }

        __riscv_vsetvl_e64m2(vlmax);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        const long long s_br =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_br, vzero64, vlmax));
        const long long s_tr =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_tr, vzero64, vlmax));
        const long long s_bl =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_bl, vzero64, vlmax));
        const long long s_tl =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_tl, vzero64, vlmax));

        return s_br - s_tr - s_bl + s_tl;
    }
}
