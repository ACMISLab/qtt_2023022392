/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2811
 * Dataset record id: teacher::codenet_675938ff190664ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_675938ff190664ff_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int solve(const int *a, int n, int p, int c, int *x, int *y) {
    int xx = 0;
    int yy = 0;
    for (int i = n - 1; i >= 0; --i) {
        if (i >= n - p) {
            x[xx++] = a[i];
        } else if (i >= n - p - c) {
            y[yy++] = a[i];
        } else {
            break;
        }
    }
    return xx + yy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, int n, int p, int c, int *x, int *y)
{
    int xx = 0;
    int yy = 0;

    if (n <= 0) {
        return 0;
    }

    long long t_x = (long long)n - (long long)p;
    long long t_y = t_x - (long long)c;

    long long stop = t_y;
    if (stop < 0) {
        stop = 0;
    }
    if (stop > (long long)n) {
        stop = (long long)n;
    }

    long long lower_x = t_x;
    if (lower_x < stop) {
        lower_x = stop;
    }
    if (lower_x < 0) {
        lower_x = 0;
    }
    if (lower_x > (long long)n) {
        lower_x = (long long)n;
    }

    long long count_x = (long long)n - lower_x;
    if (count_x < 0) {
        count_x = 0;
    }

    long long upper_y_excl = t_x;
    if (upper_y_excl < 0) {
        upper_y_excl = 0;
    }
    if (upper_y_excl > (long long)n) {
        upper_y_excl = (long long)n;
    }

    long long count_y = upper_y_excl - stop;
    if (count_y < 0) {
        count_y = 0;
    }

    int src_i = n - 1;

    long long rem = count_x;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        int start = src_i - (int)vl + 1;

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v_last = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
        vuint32m1_t v_rev = __riscv_vsub_vv_u32m1(v_last, vid, vl);

        vint32m1_t v_r = __riscv_vrgather_vv_i32m1(v, v_rev, vl);
        __riscv_vse32_v_i32m1((int32_t *)(x + xx), v_r, vl);

        xx += (int)vl;
        src_i -= (int)vl;
        rem -= (long long)vl;
    }

    rem = count_y;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        int start = src_i - (int)vl + 1;

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v_last = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
        vuint32m1_t v_rev = __riscv_vsub_vv_u32m1(v_last, vid, vl);

        vint32m1_t v_r = __riscv_vrgather_vv_i32m1(v, v_rev, vl);
        __riscv_vse32_v_i32m1((int32_t *)(y + yy), v_r, vl);

        yy += (int)vl;
        src_i -= (int)vl;
        rem -= (long long)vl;
    }

    return xx + yy;
}
