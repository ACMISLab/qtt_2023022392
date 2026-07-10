/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4362
 * Dataset record id: teacher::codenet_a7d5886f5a8d53c0_variant_a::grounded_direct_v1
 * sample_id: codenet_a7d5886f5a8d53c0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int parse_int_with_offset(const char *str, int length, int offset)
{
    char numberBuffer[16];
    int counter = 0;
    int minusFlag = 0;
    int value = 0;
    int remaining = length - offset;

    if (offset < 0)
    {
        offset = 0;
        remaining = length;
    }
    if (remaining < 0)
    {
        remaining = 0;
    }

    str = &str[offset];

    for (int i = 0; i < remaining; i++)
    {
        char ch = str[i];

        if (i == 0)
        {
            if (str[0] == '-')
            {
                minusFlag = 1;
                continue;
            }
            if (str[0] == '+')
            {
                continue;
            }
        }

        if (ch < '0' || ch > '9')
        {
            break;
        }

        if (counter == 0 && ch == '0')
        {
            continue;
        }

        if (counter >= 10)
        {
            return minusFlag ? (-2147483647 - 1) : 2147483647;
        }

        numberBuffer[counter] = ch;
        counter++;
    }

    for (int i = 0; i < counter; i++)
    {
        int digit = numberBuffer[i] - '0';

        if (value > 214748364)
        {
            return minusFlag ? (-2147483647 - 1) : 2147483647;
        }
        if (value == 214748364)
        {
            if ((!minusFlag && digit > 7) || (minusFlag && digit > 8))
            {
                return minusFlag ? (-2147483647 - 1) : 2147483647;
            }
        }

        value = value * 10 + digit;
    }

    if (minusFlag)
    {
        value = -value;
    }

    return value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_int_with_offset(const char *str, int length, int offset)
{
    char numberBuffer[16];
    int counter = 0;
    int minusFlag = 0;
    int remaining = length - offset;

    if (offset < 0)
    {
        offset = 0;
        remaining = length;
    }
    if (remaining < 0)
    {
        remaining = 0;
    }

    str = &str[offset];

    for (int i = 0; i < remaining; i++)
    {
        char ch = str[i];

        if (i == 0)
        {
            if (str[0] == '-')
            {
                minusFlag = 1;
                continue;
            }
            if (str[0] == '+')
            {
                continue;
            }
        }

        if (ch < '0' || ch > '9')
        {
            break;
        }

        if (counter == 0 && ch == '0')
        {
            continue;
        }

        if (counter >= 10)
        {
            return minusFlag ? (-2147483647 - 1) : 2147483647;
        }

        numberBuffer[counter] = ch;
        counter++;
    }

    if (counter == 0) {
        return 0;
    }

    uint32_t digits32[10];
    for (int i = 0; i < counter; ++i) {
        digits32[i] = (uint32_t)((unsigned char)numberBuffer[i] - (unsigned char)'0');
    }

    static const uint32_t weights_desc[10] = {1000000000u, 100000000u, 10000000u, 1000000u, 100000u, 10000u, 1000u, 100u, 10u, 1u};
    const uint32_t *w = weights_desc + (10 - counter);

    size_t vl = __riscv_vsetvl_e32m1((size_t)counter);
    vuint32m1_t vdig = __riscv_vle32_v_u32m1(digits32, vl);
    vuint32m1_t vwt = __riscv_vle32_v_u32m1(w, vl);
    vuint64m2_t vprod = __riscv_vwmulu_vv_u64m2(vdig, vwt, vl);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m2_u64m1(vprod, __riscv_vmv_v_x_u64m1(0, 1), vl);
    uint64_t value64 = __riscv_vmv_x_s_u64m1_u64(vsum);

    if (!minusFlag) {
        if (value64 > 2147483647ull) {
            return 2147483647;
        }
        return (int)value64;
    }

    if (value64 >= 2147483648ull) {
        return (-2147483647 - 1);
    }
    return -(int)value64;
}
