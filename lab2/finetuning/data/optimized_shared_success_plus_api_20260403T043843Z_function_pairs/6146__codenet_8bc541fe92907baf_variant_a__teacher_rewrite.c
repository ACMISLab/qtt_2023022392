/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6146
 * Dataset record id: teacher::codenet_8bc541fe92907baf_variant_a::whitelist_strict_v1
 * sample_id: codenet_8bc541fe92907baf_variant_a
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
long long stride_masked_reduce(const int *arr, int n, int stride, unsigned int mask, long long mod) {
    if (arr == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    unsigned long long m = (unsigned long long)mod;
    unsigned long long acc = 0;
    unsigned long long mul = 1 % m;
    int step = 0;

    for (int idx = 0; idx < n; idx += stride, ++step) {
        long long x = (long long)*(arr + idx);
        long long norm = x % (long long)m;
        if (norm < 0) {
            norm += (long long)m;
        }
        unsigned long long v = (unsigned long long)norm;

        if (((mask >> (step & 31)) & 1U) != 0U) {
            acc = (acc + (v * mul) % m) % m;
        } else {
            unsigned long long penalty = ((v + (unsigned long long)(step + 1)) * ((mul % m) + 1ULL)) % m;
            acc = (acc + m - penalty) % m;
        }

        mul = (mul * mul + v + (unsigned long long)(idx + 1)) % m;
    }

    return (long long)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_masked_reduce(const int *arr, int n, int stride, unsigned int mask, long long mod)
{
    if (arr == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const unsigned long m = (unsigned long)mod;
    unsigned long mul = 1UL % m;
    int idx = 0;
    int step = 0;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0ULL, vlmax);

    enum { BLOCK = 128 };

    while (idx < n) {
        unsigned long v_buf[BLOCK];
        unsigned long mul_buf[BLOCK];

        const int step_start = step;
        int idx_local = idx;
        unsigned long mul_local = mul;
        int count = 0;

        while (count < BLOCK && idx_local < n) {
            long long x = (long long)arr[idx_local];
            long long norm = x % (long long)m;
            if (norm < 0) {
                norm += (long long)m;
            }
            unsigned long v = (unsigned long)norm;

            v_buf[count] = v;
            mul_buf[count] = mul_local;

            mul_local = (mul_local * mul_local + v + (unsigned long)(idx_local + 1)) % m;

            idx_local += stride;
            ++count;
        }

        idx = idx_local;
        step = step_start + count;
        mul = mul_local;

        int off = 0;
        while (off < count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(count - off));

            vuint64m1_t vv = __riscv_vle64_v_u64m1(v_buf + off, vl);
            vuint64m1_t vmulv = __riscv_vle64_v_u64m1(mul_buf + off, vl);

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t vstep = __riscv_vadd_vx_u64m1(vid, (unsigned long long)(step_start + off), vl);
            vuint64m1_t vsh = __riscv_vand_vx_u64m1(vstep, 31ULL, vl);

            vuint64m1_t vmask = __riscv_vmv_v_x_u64m1((unsigned long long)mask, vl);
            vuint64m1_t vshifted = __riscv_vsrl_vv_u64m1(vmask, vsh, vl);
            vuint64m1_t vbit = __riscv_vand_vx_u64m1(vshifted, 1UL, vl);
            vbool64_t keep = __riscv_vmsne_vx_u64m1_b64(vbit, 0UL, vl);

            // keep: (v * mul) % m
            vuint64m1_t vprod = __riscv_vmul_vv_u64m1(vv, vmulv, vl);
            vuint64m1_t vkeep = __riscv_vremu_vx_u64m1(vprod, m, vl);

            // else: (m - (((v + (step+1)) * (mul+1)) % m)) % m
            vuint64m1_t vstep1 = __riscv_vadd_vx_u64m1(vstep, 1ULL, vl);
            vuint64m1_t vplus = __riscv_vadd_vv_u64m1(vv, vstep1, vl);
            vuint64m1_t vmul1 = __riscv_vadd_vx_u64m1(vmulv, 1ULL, vl);
            vuint64m1_t vpenprod = __riscv_vmul_vv_u64m1(vplus, vmul1, vl);
            vuint64m1_t vpen = __riscv_vremu_vx_u64m1(vpenprod, m, vl);

            vuint64m1_t vmvec = __riscv_vmv_v_x_u64m1(m, vl);
            vuint64m1_t velse = __riscv_vsub_vv_u64m1(vmvec, vpen, vl);
            velse = __riscv_vremu_vx_u64m1(velse, m, vl);

            vuint64m1_t vcontrib = __riscv_vmerge_vvm_u64m1(velse, vkeep, keep, vl);

            vacc = __riscv_vadd_vv_u64m1(vacc, vcontrib, vl);
            vbool64_t ge = __riscv_vmsgeu_vx_u64m1_b64(vacc, m, vl);
            vuint64m1_t vsub = __riscv_vmerge_vxm_u64m1(vmvec, 0UL, ge, vl);
            vacc = __riscv_vsub_vv_u64m1(vacc, vsub, vl);

            off += (int)vl;
        }
    }

    const size_t vlmax2 = __riscv_vsetvl_e64m1((size_t)-1);
    unsigned long tmp[vlmax2];
    __riscv_vse64_v_u64m1(tmp, vacc, vlmax2);

    unsigned __int128 sum = 0;
    for (size_t j = 0; j < vlmax2; ++j) {
        sum += (unsigned __int128)tmp[j];
    }

    return (long long)((unsigned long)(sum % (unsigned __int128)m));
}
