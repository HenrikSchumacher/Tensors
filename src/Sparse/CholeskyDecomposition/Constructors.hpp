public:

/*!@brief Initialization by sparsity pattern, nonzero values, and matrix reordering.
 
 * This is the most useful constructor in general.
 *
 * If `args.thread_count > 0`, then this number of threads is used. Otherwise, `permutation.ThreadCount()` is used to determine the number of threads.
 *
 * @param A_outer Row pointers of the matrix for factorize (CSR format). Must be of size `permutation.Size() + 1`
 *
 * @param A_inner Column indices of the matrix to factorize (CSR format). Must be of size `A_outer[row_count]`. Values must lie in `[0,permutation.Size()[`.
 *
 * @param A_values The nonzero values of the matrix. Must be of size least `A_outer[row_count]`. Can be `nullptr`, in which case the numerical factorization is delayed. Nonzero values can later supplied with the routine `NumericFactorization`.
 *
 * @param permutation An permutation stored in an instance of `Permutation`. Should be a fill-in reducing permutation.
 *
 * @param args Further settings for the internal algorithms. Most notable is `args.thread_count`, which specifies the number of employed threads (only active if `parQ` is true).
 */

template<IntQ ExtLInt, IntQ ExtInt, typename ExtScal = Scal>
CholeskyDecomposition(
    cptr<ExtLInt> A_outer,
    cptr<ExtInt>  A_inner,
    cptr<ExtScal> A_values,
    Permutation_T && permutation,
    cref<Settings_T> args = Settings_T{}
)
:   n { Ramp(permutation.Size()) }
{
    TOOLS_PTIMER(timer, ClassName() + "( " + TypeName<ExtLInt> + "*, " + TypeName<ExtInt> + "*, " + TypeName<ExtScal> + "*, " + Permutation_T::ClassName() + " )");
    
    Settings_T args_ = args;
    
    args_.permutation_method = permutation.TrivialQ() ? PermutationMethod_T::Identity : PermutationMethod_T::Manual;
    
    Initialize(A_outer, A_inner, A_values, std::move(permutation), args_);
}


template<IntQ ExtLInt, IntQ ExtInt>
CholeskyDecomposition(
    cptr<ExtLInt> A_outer,
    cptr<ExtInt>  A_inner,
    Permutation_T && permutation,
    Settings_T args = Settings_T{}
)
:   CholeskyDecomposition( A_outer, A_inner, static_cast<Scal *>(nullptr), std::move(permutation), args)
{}


/*!@brief Initialization by sparsity pattern, nonzero values, and by matrix reordering. Pure pointer interface.
 
 * This is the most useful constructor in general.
 *
 * @param A_outer Row pointers of the matrix for factorize (CSR format). Must be of size at least `row_count + 1`
 *
 * @param A_inner Column indices of the matrix to factorize (CSR format). Must be of size at least `A_outer[row_count]`. Values must lie in `[0,row_count[`.
 
 * @param A_values The nonzero values of the matrix. Must be of size least `A_outer[row_count]`. Can be `nullptr`, in which case the numerical factorization is delayed. Nonzero values can later supplied with the routine `NumericFactorization`.
 *
 * @param permutation Must be a permutation of `{0,1,...,row_count - 1}` or `nullptr`. Should be a fill-in reducing permutation. If equal to `nullptr`, a permutation according to `args.permutation_method` is computed.
 *
 * @param row_count The number of rows and columns. (The input matrix must be square.)
 *
 * @param args Further settings for the internal algorithms. Most notable is `args.thread_count`, which specifies the number of employed threads (only active if `parQ` is true).
 */
template<IntQ ExtLInt, IntQ ExtInt, typename ExtScal, IntQ ExtInt2, IntQ ExtInt3>
CholeskyDecomposition(
    cptr<ExtLInt>  A_outer,
    cptr<ExtInt>   A_inner,
    cptr<ExtScal>  A_values,
    cptr<ExtInt2>  permutation,
    const ExtInt3  row_count,
    cref<Settings_T> args = Settings_T{}
)
{
    [[maybe_unused]] constexpr auto tag = ClassName() + "( " + TypeName<ExtLInt> + "*, " + TypeName<ExtInt> + "*, " + TypeName<ExtScal> + "*, " + TypeName<ExtInt2> + "*, " + TypeName<ExtInt3> + " )";
    
    TOOLS_PTIMER(timer, MethodName(tag));

    Settings_T new_args = args;
    
    new_args.thread_count = TruncateThreadCount<Int,parQ>(args.thread_count);
    
    Initialize(A_outer, A_inner, A_values, permutation, row_count, new_args);
}

/*!@brief Initialization by sparsity pattern and by matrix reordering.
 
 * This is the most useful constructor in general. Nonzero values can later supplied with the routine `NumericFactorization`.
 *
 * @param A_outer Row pointers of the matrix for factorize (CSR format). Must be of size least `row_count + 1`
 *
 * @param A_inner Column indices of the matrix to factorize (CSR format). Must be of size at least `A_outer[row_count]`. Values must lie in `[0,row_count[`.
 *
 * @param permutation Must be a permutation of `{0,1,...,row_count - 1}` or `nullptr`. Should be a fill-in reducing permutation. If equal to `nullptr`, a permutation according to `args.permutation_method` is computed.
 *
 * @param row_count The number of rows and columns. (The input matrix must be square.)
 *
 * @param args Further settings for the internal algorithms. Most notable is `args.thread_count`, which specifies the number of employed threads (only active if `parQ` is true).
 */

template<IntQ ExtLInt, IntQ ExtInt, IntQ ExtInt2, IntQ ExtInt3>
CholeskyDecomposition(
    cptr<ExtLInt>  A_outer,
    cptr<ExtInt>   A_inner,
    cptr<ExtInt2>  permutation,
    const ExtInt3  row_count,
    cref<Settings_T> args = Settings_T{}
)
:   CholeskyDecomposition( A_outer, A_inner, static_cast<Scal *>(nullptr), permutation, row_count, args)
{
    [[maybe_unused]] constexpr auto tag = ClassName() + "( " + TypeName<ExtLInt> + "*, " + TypeName<ExtInt> + "*, " + TypeName<ExtInt2> + "*, " + TypeName<ExtInt3> + " )";
    
    TOOLS_PTIMER(timer, MethodName(tag));
}


CholeskyDecomposition(
    cref<BinaryMatrix_T> matrix_pattern,
    Permutation_T && permutation,
    cref<Settings_T> args = Settings_T{}
)
:   CholeskyDecomposition(
        matrix_pattern.Outer().data(),
        matrix_pattern.Inner().data(),
        static_cast<Scal *>(nullptr),
        std::move(permutation),
        args
    )
{
    [[maybe_unused]] constexpr auto tag = ct_string("CholeskyDecomposition") + "(" + BinaryMatrix_T::ClassName() + "&&, " + Permutation_T::ClassName() + "&&)";
    
    TOOLS_PTIMER(timer,MethodName(tag));
}

CholeskyDecomposition(
    cref<Matrix_T> matrix,
    Permutation_T && permutation,
    cref<Settings_T> args = Settings_T{}
)
{
    [[maybe_unused]] constexpr auto tag = ct_string("CholeskyDecomposition") + "(" + Matrix_T::ClassName() + "&&, " + Permutation_T::ClassName() + "&&)";
    
    TOOLS_PTIMER(timer,MethodName(tag));
    
    Settings_T new_args = args;
    
    if( std::cmp_greater(args.thread_count, Int{0}) )
    {
        new_args.thread_count = TruncateThreadCount<Int,parQ>(args.thread_count);
    }
    else
    {
        new_args.thread_count = Max(
            TruncateThreadCount<Int,parQ>(matrix.ThreadCount()),
            TruncateThreadCount<Int,parQ>(permutation.ThreadCount())
        );
    }
    
    *this = CholeskyDecomposition(
        matrix.Outer().data(),
        matrix.Inner().data(),
        matrix.Values().data(),
        std::move(permutation),
        new_args
    );
}

CholeskyDecomposition(
    cref<Matrix_T> matrix,
    cref<Settings_T> args = Settings_T{}
)
{
    [[maybe_unused]] constexpr auto tag = ct_string("CholeskyDecomposition") + "(" + Matrix_T::ClassName() + "&)";
    
    TOOLS_PTIMER(timer,MethodName(tag));
    
    Settings_T new_args = args;
    
    if( std::cmp_greater(args.thread_count, Int{0}) )
    {
        new_args.thread_count = TruncateThreadCount<Int,parQ>(args.thread_count);
    }
    else
    {
        new_args.thread_count = TruncateThreadCount<Int,parQ>(matrix.ThreadCount());
    }

    //TODO: I am a bit unhappy about this copy.
    Initialize(
        matrix.Outer().data(),
        matrix.Inner().data(),
        matrix.Values().data(),
        static_cast<Int *>(nullptr),
        matrix.RowCount(),
        new_args
    );
}


private:


/*!@brief The working horse for all nontrivial constructors: 3-pointer + `Permutation_T` version.*/
template<IntQ ExtLInt, IntQ ExtInt, typename ExtScal = Scal>
void Initialize(
    cptr<ExtLInt> A_outer,
    cptr<ExtInt>  A_inner,
    cptr<ExtScal> A_values,
    Permutation_T && permutation,
    cref<Settings_T> args = Settings_T{}
)
{
    constexpr auto tag = ct_string("Initialize") + "( " + TypeName<ExtLInt> + "*, " + TypeName<ExtInt> + "*, " + TypeName<ExtScal> + "*, " + Permutation_T::ClassName() + " )";
    
    TOOLS_PTIMER(timer,MethodName(tag));
    
    n = Ramp(permutation.Size());
    
    settings = args;
    
    if( std::cmp_greater(args.thread_count, Int{0}) )
    {
        settings.thread_count = TruncateThreadCount<Int,parQ>(args.thread_count);
    }
    else
    {
        settings.thread_count = TruncateThreadCount<Int,parQ>(permutation.ThreadCount());
    }

    // We change the number of threads used in the permutation.
    // TODO: It is a bit silly to make a copy here. But it is also not a big issue.
    if( std::cmp_equal(permutation.ThreadCount(), ThreadCount()) )
    {
        perm = std::move(permutation);
    }
    else
    {
        perm = Permutation_T(permutation.GetPermutation().data(), n, Inverse::False, ThreadCount());
    }
    
    A = BinaryMatrix_T( A_outer, A_inner, n, n, ThreadCount() );
    
    
//    Init();// Used to be called here; can now be inlined.
    if( n <= Int{0} )
    {
        Msgr::eprint(tag, "Size n = ", n, " of matrix is <= 0.");
    }
    A.RequireDiag();
    CheckDiagonal();
    row_mutexes = std::vector<std::mutex> ( static_cast<Size_T>(n) );
    
    A_val = Tensor1<Scal,LInt>( A.NonzeroCount() );

    if( !perm.TrivialQ() )
    {
        A_inner_perm = A.Permute(perm, perm);
    }

    SetSupernodeStrategy(args.supernode_strategy);
    SetFactorizationMethod(args.factorization_method);

    if( args.delay_symbolicQ )
    {
        if( !args.delay_valuesQ && (A_values != nullptr) )
        {
            ReadNonzeroValues(A_values,args.regularizer);
        }
        return;
    }
    
    SymbolicFactorization();
    
    if( A_values == nullptr ) { return; }
    
    if( args.delay_valuesQ ) { return; }
    
    if( !values_loadedQ )
    {
        ReadNonzeroValues(A_values,args.regularizer);
    }
    
    if( args.delay_numericQ ) { return; }

    NumericFactorization();
}


/*!@brief The working horse for all nontrivial only-pointers constructors; 4-pointer version.*/
template<IntQ ExtLInt, IntQ ExtInt, typename ExtScal = Scal, IntQ ExtInt2, IntQ ExtInt3>
void Initialize(
    cptr<ExtLInt> A_outer,
    cptr<ExtInt>  A_inner,
    cptr<ExtScal> A_values,
    cptr<ExtInt2> permutation,
    const ExtInt3 row_count,
    cref<Settings_T> args = Settings_T{}
)
{
    [[maybe_unused]] constexpr auto tag = ct_string("Initialize") + "( " + TypeName<ExtLInt> + "*, " + TypeName<ExtInt> + "*, " + TypeName<ExtScal> + "*, " + TypeName<ExtInt2> + "*, " + TypeName<ExtInt3> + " )";
    
    TOOLS_PTIMER(timer,MethodName(tag));
    
    Permutation_T new_perm;
    
    if( permutation == nullptr )
    {
        switch(args.permutation_method)
        {
            case PermutationMethod_T::AMD:
            {
#ifdef TENSORS_HAS_AMD
                new_perm = Sparse::ApproximateMinimumDegree<Int,parQ>()(
                    A_outer, A_inner, row_count, args.thread_count
                );
                break;
#else
                Msgr::eprint(tag, "Sparse::ApproximateMinimumDegree not available. Aborting. You might want try a another setting for `permutation_method` or call the constructor with a manually defined permutation vector.");
                return;
#endif
                
            }
            case PermutationMethod_T::Metis:
            {
#ifdef TENSORS_HAS_METIS
                new_perm = Sparse::Metis<Int,parQ>()(
                    A_outer, A_inner, row_count, args.thread_count
                );
                break;
#else
                Msgr::wprint(tag, "Sparse::Metis not available. Using trivial matrix permutation. You might want try a another setting for `permutation_method` or call the constructor with a manually defined permutation vector.");
                return;
#endif
            }
            default:
            {
                new_perm = Permutation_T(row_count, args.thread_count);
                break;
            }
        }
    }
    else
    {
        new_perm = Permutation_T(permutation, row_count, Inverse::False, args.thread_count);
    }
    
    Initialize(A_outer, A_inner, A_values, std::move(new_perm), args);
}
