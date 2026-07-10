/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6889
 * Dataset record id: teacher::codenet_790930dd96fbca6c_variant_a::grounded_direct_v1
 * sample_id: codenet_790930dd96fbca6c_variant_a
 * split: val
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
int check_and_store_signature(const int *src, int n, int stride, int target_sum,
                              int *bookcheck, int max_rows, int row_width, int *ans) {
    int i, j, r;
    int sum = 0;
    int candidate[256];

    if (src == 0 || bookcheck == 0 || ans == 0) return -1;
    if (n <= 0 || stride <= 0 || max_rows <= 0 || row_width < n || n > 256) return -1;
    if (*ans < 0 || *ans > max_rows) return -1;

    for (i = 0; i < n; i++) {
        int v = src[i * stride];
        candidate[i] = v;
        sum += v;
    }

    if (sum != target_sum) return 0;

    for (i = 1; i < n; i++) {
        int key = candidate[i];
        j = i - 1;
        while (j >= 0 && candidate[j] < key) {
            candidate[j + 1] = candidate[j];
            j--;
        }
        candidate[j + 1] = key;
    }

    for (r = 0; r < *ans; r++) {
        int same = 1;
        int base = r * row_width;
        for (i = 0; i < n; i++) {
            if (bookcheck[base + i] != candidate[i]) {
                same = 0;
                break;
            }
        }
        if (same) return 0;
    }

    if (*ans == max_rows) return -1;

    {
        int base = (*ans) * row_width;
        for (i = 0; i < n; i++) {
            bookcheck[base + i] = candidate[i];
        }
    }

    (*ans)++;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_and_store_signature(const int *src, int n, int stride, int target_sum, int *bookcheck, int max_rows, int row_width, int *ans)
{
    int i, j, r;
    int sum = 0;
    int candidate[256];

    if (src == 0 || bookcheck == 0 || ans == 0) return -1;
    if (n <= 0 || stride <= 0 || max_rows <= 0 || row_width < n || n > 256) return -1;
    if (*ans < 0 || *ans > max_rows) return -1;

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vbool32_t mall = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)-1, vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        vint32m1_t vacc = vzero;

        for (i = 0; i < n; i += (int)vlmax) {
            const int rem = n - i;
            const vbool32_t m = ((size_t)rem >= vlmax) ? mall
                                                       : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);
            vs = __riscv_vmerge_vxm_i32m1(vs, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(candidate + i), vs, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vs, vlmax);
        }

        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum = (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    if (sum != target_sum) return 0;

    for (i = 1; i < n; i++) {
        int key = candidate[i];
        j = i - 1;
        while (j >= 0 && candidate[j] < key) {
            candidate[j + 1] = candidate[j];
            j--;
        }
        candidate[j + 1] = key;
    }

    for (r = 0; r < *ans; r++) {
        int same = 1;
        int base = r * row_width;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vbool32_t mall = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)-1, vlmax);

        for (i = 0; i < n; i += (int)vlmax) {
            const int rem = n - i;
            const vbool32_t m = ((size_t)rem >= vlmax) ? mall
                                                       : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            vint32m1_t vrow = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(bookcheck + base + i), vlmax);
            vint32m1_t vcan = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(candidate + i), vlmax);
            const vbool32_t minv = __riscv_vmnot_m_b32(m, vlmax);
            vrow = __riscv_vmerge_vxm_i32m1(vrow, 0, minv, vlmax);
            vcan = __riscv_vmerge_vxm_i32m1(vcan, 0, minv, vlmax);

            vbool32_t mmis = __riscv_vmsne_vv_i32m1_b32(vrow, vcan, vlmax);
            mmis = __riscv_vmand_mm_b32(mmis, m, vlmax);
            if (__riscv_vcpop_m_b32(mmis, vlmax) != 0) {
                same = 0;
                break;
            }
        }
        if (same) return 0;
    }

    if (*ans == max_rows) return -1;

    {
        int base = (*ans) * row_width;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vbool32_t mall = __riscv_vmsne_vx_u32m1_b32(vid, (uint32_t)-1, vlmax);

        for (i = 0; i < n; i += (int)vlmax) {
            const int rem = n - i;
            const vbool32_t m = ((size_t)rem >= vlmax) ? mall
                                                       : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const vint32m1_t vc = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(candidate + i), vlmax);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(bookcheck + base + i), vc, vlmax);
        }
    }

    (*ans)++;
    return 1;
}
