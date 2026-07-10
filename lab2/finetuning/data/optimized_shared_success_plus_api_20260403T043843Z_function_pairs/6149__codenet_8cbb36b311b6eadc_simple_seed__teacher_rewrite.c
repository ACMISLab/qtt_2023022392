/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6149
 * Dataset record id: teacher::codenet_8cbb36b311b6eadc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8cbb36b311b6eadc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int build_prime_list_simple(int max_n, int *prime, int *flag) {
    int ptr = 0;
    if (max_n >= 2) {
        prime[ptr++] = 2;
    }
    if (max_n >= 1) {
        flag[1] = 1;
    }
    for (int i = 3; i <= max_n; i += 2) {
        if (!flag[i]) {
            prime[ptr++] = i;
        }
        if (i + 1 <= max_n) {
            flag[i + 1] = 1;
        }
    }
    return ptr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_list_simple(int max_n, int *prime, int *flag)
{
    int ptr = 0;

    if (max_n >= 2) {
        prime[ptr++] = 2;
    }
    if (max_n >= 1) {
        flag[1] = 1;
    }
    if (max_n < 3) {
        return ptr;
    }

    if (max_n >= 4) {
        const ptrdiff_t stride = (ptrdiff_t)(2 * (int)sizeof(int));
        int e = 4;
        size_t even_cnt = (size_t)((max_n - 4) / 2 + 1);
        for (size_t done = 0; done < even_cnt;) {
            size_t vl = __riscv_vsetvl_e32m1(even_cnt - done);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(flag + e + (int)(2 * done)), stride, vone, vl);
            done += vl;
        }
    }

    {
        const ptrdiff_t stride = (ptrdiff_t)(2 * (int)sizeof(int));
        int i = 3;
        while (i <= max_n) {
            size_t remaining_odds = (size_t)((max_n - i) / 2 + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining_odds);

            vint32m1_t vflag = __riscv_vlse32_v_i32m1((const int32_t *)(flag + i), stride, vl);
            vbool32_t m_ok = __riscv_vmseq_vx_i32m1_b32(vflag, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vindex =
                __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2, vl), (uint32_t)i, vl);

            size_t cnt = (size_t)__riscv_vcpop_m_b32(m_ok, vl);
            if (cnt) {
                vuint32m1_t vcomp = __riscv_vcompress_vm_u32m1(vindex, m_ok, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(prime + ptr), vcomp, cnt);
                ptr += (int)cnt;
            }

            i += (int)(2 * vl);
        }
    }

    return ptr;
}
