/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6542
 * Dataset record id: teacher::codenet_1f3a382e824c7d59_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f3a382e824c7d59_variant_a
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
int evaluate_strided_guess(const int *imagine_num, const int *guess_num, int len, int stride, int *hit_out, int *blow_out) {
    int hit = 0;
    int blow = 0;
    int freq_imagine[32] = {0};
    int freq_guess[32] = {0};

    if (!imagine_num || !guess_num || !hit_out || !blow_out || len <= 0 || stride <= 0) {
        if (hit_out) {
            *hit_out = 0;
        }
        if (blow_out) {
            *blow_out = 0;
        }
        return -1;
    }

    for (int i = 0; i < len; ++i) {
        int idx = i * stride;
        int a = imagine_num[idx];
        int b = guess_num[idx];

        if (a == b) {
            hit++;
        } else {
            freq_imagine[((unsigned int)a) & 31u]++;
            freq_guess[((unsigned int)b) & 31u]++;
        }
    }

    for (int k = 0; k < 32; ++k) {
        blow += (freq_imagine[k] < freq_guess[k]) ? freq_imagine[k] : freq_guess[k];
    }

    *hit_out = hit;
    *blow_out = blow;
    return hit * 4 + blow;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_strided_guess(const int *imagine_num, const int *guess_num, int len, int stride, int *hit_out, int *blow_out)
{
    int hit = 0;
    int blow = 0;
    int freq_imagine[32] = {0};
    int freq_guess[32] = {0};

    if (!imagine_num || !guess_num || !hit_out || !blow_out || len <= 0 || stride <= 0) {
        if (hit_out) {
            *hit_out = 0;
        }
        if (blow_out) {
            *blow_out = 0;
        }
        return -1;
    }

    const int *pa = imagine_num;
    const int *pb = guess_num;
    for (int i = 0; i < len; ++i) {
        int a = *pa;
        int b = *pb;
        if (a == b) {
            hit++;
        } else {
            freq_imagine[((unsigned int)a) & 31u]++;
            freq_guess[((unsigned int)b) & 31u]++;
        }
        pa += stride;
        pb += stride;
    }

    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)32);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k < 32; k += (int)vl) {
            vint32m1_t va = __riscv_vle32_v_i32m1(freq_imagine + k, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(freq_guess + k, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmin, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, (size_t)1), vl);
        int32_t blow32;
        __riscv_vse32_v_i32m1(&blow32, red, (size_t)1);
        blow = (int)blow32;
    }

    *hit_out = hit;
    *blow_out = blow;
    return hit * 4 + blow;
}
