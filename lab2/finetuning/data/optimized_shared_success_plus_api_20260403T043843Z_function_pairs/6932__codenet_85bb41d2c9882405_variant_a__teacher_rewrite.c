/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6932
 * Dataset record id: teacher::codenet_85bb41d2c9882405_variant_a::grounded_direct_v1
 * sample_id: codenet_85bb41d2c9882405_variant_a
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
int prune_strided_multiples_reduce(const int *data, int n, int stride, int min_abs, unsigned char *keep, long long *sum_out)
{
    int i;
    int kept_count = 0;
    long long sum = 0;

    if (sum_out != 0) {
        *sum_out = 0;
    }
    if (data == 0 || keep == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (i = 0; i < n; ++i) {
        int base, j;
        if (!keep[i]) {
            continue;
        }

        base = data[i];
        if (base < 0) {
            base = -base;
        }
        if (base <= 1 || base <= min_abs) {
            continue;
        }

        for (j = i + stride; j < n; j += stride) {
            int v;
            if (!keep[j]) {
                continue;
            }
            v = data[j];
            if (v < 0) {
                v = -v;
            }
            if (v >= base && (v % base) == 0) {
                keep[j] = 0;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (keep[i]) {
            sum += data[i];
            ++kept_count;
        }
    }

    *sum_out = sum;
    return kept_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_strided_multiples_reduce(const int *data, int n, int stride, int min_abs, unsigned char *keep, long long *sum_out)
{
    int i;
    int kept_count = 0;
    long long sum = 0;

    if (sum_out != 0) {
        *sum_out = 0;
    }
    if (data == 0 || keep == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        int64_t *keep64 = (int64_t *)(void *)keep;
        size_t blocks = (size_t)n >> 3;
        size_t done = 0;
        const int64_t ones = 0x0101010101010101LL;
        while (done < blocks) {
            size_t vl = __riscv_vsetvl_e64m1(blocks - done);
            vint64m1_t vones = __riscv_vmv_v_x_i64m1(ones, vl);
            __riscv_vse64_v_i64m1(keep64 + done, vones, vl);
            done += vl;
        }
        for (i = (int)(blocks << 3); i < n; ++i) {
            keep[i] = 1;
        }
    }

    for (i = 0; i < n; ++i) {
        int base, j;
        if (!keep[i]) {
            continue;
        }

        base = data[i];
        if (base < 0) {
            base = -base;
        }
        if (base <= 1 || base <= min_abs) {
            continue;
        }

        for (j = i + stride; j < n; j += stride) {
            int v;
            if (!keep[j]) {
                continue;
            }
            v = data[j];
            if (v < 0) {
                v = -v;
            }
            if (v >= base && (v % base) == 0) {
                keep[j] = 0;
            }
        }
    }

    {
        size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
        int idx = 0;

        while (idx < n) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(n - idx));

            vuint8mf4_t vk8 = __riscv_vle8_v_u8mf4((const uint8_t *)(keep + idx), vl);
            vuint32m1_t vk32 = __riscv_vzext_vf4_u32m1(vk8, vl);
            vbool32_t m = __riscv_vmsne_vx_u32m1_b32(vk32, 0, vl);

            kept_count += (int)__riscv_vcpop_m_b32(m, vl);

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vdata = __riscv_vle32_v_i32m1((const int32_t *)(data + idx), vl);
            vdata = __riscv_vmerge_vvm_i32m1(vzero32, vdata, m, vl);
            vint64m2_t vdata64 = __riscv_vsext_vf2_i64m2(vdata, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vdata64, vl);

            idx += (int)vl;
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax64);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64);
        sum = __riscv_vmv_x_s_i64m1_i64(vsum);
    }

    *sum_out = sum;
    return kept_count;
}
