/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1755
 * Dataset record id: teacher::codenet_3ed2b4234e15c4a4_variant_a::grounded_direct_v1
 * sample_id: codenet_3ed2b4234e15c4a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int hierarchical_strided_reduce(const int *x, int n, int stride, int mod) {
    if (x == 0 || n <= 0 || stride <= 0 || mod <= 1) return 0;

    long long total = 0;
    int processed = 0;
    int block = 1;
    int block_id = 0;

    while (processed < n) {
        if (processed + block > n) block = n - processed;

        long long acc = 0;
        int i = 0;
        while (i < block) {
            int idx = (processed + i) * stride;
            long long v = x[idx];
            if ((idx & 1) == 0) acc += v;
            else acc -= v;

            if (acc >= mod || acc <= -mod) acc %= mod;
            i++;
        }

        acc %= mod;
        if (acc < 0) acc += mod;

        long long weight = 1;
        long long base = (acc + (long long)block + 1) % mod;
        int exp = block;
        while (exp > 0) {
            if (exp & 1) weight = (weight * base) % mod;
            base = (base * base) % mod;
            exp >>= 1;
        }

        if (block_id & 1) total = (total + mod - weight) % mod;
        else total = (total + weight) % mod;

        processed += block;
        block_id++;

        if (processed < n) {
            int remain = n - processed;
            if (block <= remain / 2) block *= 2;
            else block = remain;
        }
    }

    return (int)(total % mod);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int hierarchical_strided_reduce(const int *x, int n, int stride, int mod)
{
    if (x == 0 || n <= 0 || stride <= 0 || mod <= 1) return 0;

    long long total = 0;
    int processed = 0;
    int block = 1;
    int block_id = 0;
    const ptrdiff_t stride_elems = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = stride_elems * (ptrdiff_t)sizeof(int);
    const int stride_is_odd = stride & 1;

    while (processed < n) {
        if (processed + block > n) block = n - processed;

        long long acc;
        if (!stride_is_odd) {
            size_t rem = (size_t)block;
            const int *ptr = x + (ptrdiff_t)processed * stride_elems;
            const size_t vlmax = __riscv_vsetvl_e32m1(rem);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t vx = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
                vint64m2_t w = __riscv_vsext_vf2_i64m2(vx, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
                ptr += (ptrdiff_t)vl * stride_elems;
                rem -= vl;
            }

            vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
            long sum = 0;
            __riscv_vse64_v_i64m1(&sum, red, __riscv_vsetvl_e64m1(1));
            acc = (long long)sum;
        } else {
            const ptrdiff_t stride2_elems = stride_elems * (ptrdiff_t)2;
            const ptrdiff_t byte_stride2 = byte_stride * (ptrdiff_t)2;
            const size_t cnt0 = ((size_t)block + 1u) / 2u;
            const size_t cnt1 = (size_t)block / 2u;

            long sum0 = 0;
            if (cnt0 != 0) {
                size_t rem0 = cnt0;
                const int *ptr0 = x + (ptrdiff_t)processed * stride_elems;
                const size_t vlmax0 = __riscv_vsetvl_e32m1(rem0);
                vint64m2_t vacc0 = __riscv_vmv_v_x_i64m2(0, vlmax0);
                while (rem0 > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem0);
                    vint32m1_t vx = __riscv_vlse32_v_i32m1(ptr0, byte_stride2, vl);
                    vint64m2_t w = __riscv_vsext_vf2_i64m2(vx, vl);
                    vacc0 = __riscv_vadd_vv_i64m2(vacc0, w, vl);
                    ptr0 += (ptrdiff_t)vl * stride2_elems;
                    rem0 -= vl;
                }
                vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc0, z64, vlmax0);
                __riscv_vse64_v_i64m1(&sum0, red, __riscv_vsetvl_e64m1(1));
            }

            long sum1 = 0;
            if (cnt1 != 0) {
                size_t rem1 = cnt1;
                const int *ptr1 = x + (ptrdiff_t)(processed + 1) * stride_elems;
                const size_t vlmax1 = __riscv_vsetvl_e32m1(rem1);
                vint64m2_t vacc1 = __riscv_vmv_v_x_i64m2(0, vlmax1);
                while (rem1 > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem1);
                    vint32m1_t vx = __riscv_vlse32_v_i32m1(ptr1, byte_stride2, vl);
                    vint64m2_t w = __riscv_vsext_vf2_i64m2(vx, vl);
                    vacc1 = __riscv_vadd_vv_i64m2(vacc1, w, vl);
                    ptr1 += (ptrdiff_t)vl * stride2_elems;
                    rem1 -= vl;
                }
                vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc1, z64, vlmax1);
                __riscv_vse64_v_i64m1(&sum1, red, __riscv_vsetvl_e64m1(1));
            }

            if ((processed & 1) == 0) acc = (long long)sum0 - (long long)sum1;
            else acc = (long long)sum1 - (long long)sum0;
        }

        acc %= mod;
        if (acc < 0) acc += mod;

        long long weight = 1;
        long long base = (acc + (long long)block + 1) % mod;
        int exp = block;
        while (exp > 0) {
            if (exp & 1) weight = (weight * base) % mod;
            base = (base * base) % mod;
            exp >>= 1;
        }

        if (block_id & 1) total = (total + mod - weight) % mod;
        else total = (total + weight) % mod;

        processed += block;
        block_id++;

        if (processed < n) {
            int remain = n - processed;
            if (block <= remain / 2) block *= 2;
            else block = remain;
        }
    }

    return (int)(total % mod);
}
