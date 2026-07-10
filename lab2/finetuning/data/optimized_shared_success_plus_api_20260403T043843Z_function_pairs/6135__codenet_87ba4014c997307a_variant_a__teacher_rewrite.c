/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6135
 * Dataset record id: teacher::codenet_87ba4014c997307a_variant_a::whitelist_strict_v1
 * sample_id: codenet_87ba4014c997307a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int query_max_segment(const int *tree, int n, int l, int r){
    int res = -2147483647 - 1;
    for (l += n, r += n; l < r; l >>= 1, r >>= 1) {
        if (l & 1) {
            int v = tree[l];
            if (v > res) {
                res = v;
            }
            l++;
        }
        if (r & 1) {
            r--;
            int v = tree[r];
            if (v > res) {
                res = v;
            }
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int query_max_segment(const int *tree, int n, int l, int r){
    int vals[128];
    int cnt = 0;

    for (l += n, r += n; l < r; l >>= 1, r >>= 1) {
        if (l & 1) {
            vals[cnt++] = tree[l++];
        }
        if (r & 1) {
            vals[cnt++] = tree[--r];
        }
    }

    if (cnt == 0) {
        return -2147483647 - 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);

    int i = 0;
    for (; i + (int)vlmax <= cnt; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(vals + i, vlmax);
        vacc = __riscv_vmax_vv_i32m1(vacc, v, vlmax);
    }
    if (i < cnt) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(vals + i, vl);
        vacc = __riscv_vmax_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
    vint32m1_t vres = __riscv_vredmax_vs_i32m1_i32m1(vacc, init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
