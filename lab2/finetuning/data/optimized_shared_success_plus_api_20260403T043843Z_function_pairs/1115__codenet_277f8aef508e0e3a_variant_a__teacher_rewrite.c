/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1115
 * Dataset record id: teacher::codenet_277f8aef508e0e3a_variant_a::grounded_direct_v1
 * sample_id: codenet_277f8aef508e0e3a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_stride_pattern_permutations(const int *src, int n, int s, int stride) {
    if (src == 0 || n <= 0 || n > 12 || stride <= 0) return 0;

    int a[12];
    for (int i = 0; i < n; ++i) a[i] = src[i];

    for (int i = 1; i < n; ++i) {
        int key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    int count = 0;
    while (1) {
        int sum = 0;
        for (int i = 0; i < n; ++i) {
            int idx = (i * stride) % n;
            int v = *(a + idx);
            if ((i & 1) == 0) {
                sum += v;
            } else if (v > 0) {
                sum -= v;
            } else {
                sum += v;
            }
        }
        if (sum == s) ++count;

        int k = n - 2;
        while (k >= 0 && a[k] >= a[k + 1]) --k;
        if (k < 0) break;

        int l = n - 1;
        while (a[l] <= a[k]) --l;

        int tmp = a[k];
        a[k] = a[l];
        a[l] = tmp;

        for (int i = k + 1, j = n - 1; i < j; ++i, --j) {
            tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    int d = 1;
    for (int i = 2; i <= n; ++i) d *= i;
    return d > 0 ? count / d : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_pattern_permutations(const int *src, int n, int s, int stride)
{
    if (src == 0 || n <= 0 || n > 12 || stride <= 0) return 0;

    int a[12];
    for (int i = 0; i < n; ++i) a[i] = src[i];

    for (int i = 1; i < n; ++i) {
        int key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }

    int count = 0;
    uint32_t offs[12];
    for (int i = 0; i < n; ++i) {
        int idx = (int)(((long long)i * (long long)stride) % (long long)n);
        offs[i] = (uint32_t)((unsigned)idx * (unsigned)sizeof(int));
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t voff = __riscv_vle32_v_u32m1(offs, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vid, 1u, vl);
    vbool32_t even_m = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    while (1) {
        vint32m1_t vv = __riscv_vluxei32_v_i32m1((const int32_t *)a, voff, vl);
        vbool32_t pos_m = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
        vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vv, vneg, pos_m, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vodd, vv, even_m, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcontrib, vzero, vl);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, red, 1);

        if (sum == s) ++count;

        int k = n - 2;
        while (k >= 0 && a[k] >= a[k + 1]) --k;
        if (k < 0) break;

        int l = n - 1;
        while (a[l] <= a[k]) --l;

        int tmp = a[k];
        a[k] = a[l];
        a[l] = tmp;

        for (int i = k + 1, j = n - 1; i < j; ++i, --j) {
            tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    int d = 1;
    for (int i = 2; i <= n; ++i) d *= i;
    return d > 0 ? count / d : 0;
}
