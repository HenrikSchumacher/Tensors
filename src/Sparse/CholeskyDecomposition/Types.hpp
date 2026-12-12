public:
using BinaryMatrix_T     = Sparse::BinaryMatrixCSR<Int,LInt,parQ>;
using Matrix_T           = Sparse::MatrixCSR<Scal,Int,LInt,parQ>;
using Tree_T             = Tree<Int,parQ>;
using Permutation_T      = Permutation<Int,parQ>;

using Factorizer_LL_T    = CholeskyFactorizer_LeftLooking<Scal,Int,LInt>;
using Factorizer_MF_T    = CholeskyFactorizer_Multifrontal<Scal,Int,LInt>;

using Update_T           = Tensor2<Scal,LInt>;
//            using Update_T           = Scal *;

friend Factorizer_LL_T;
friend Factorizer_MF_T;

friend class UpperSolver<false,Scal,Int,LInt>;
friend class UpperSolver<true, Scal,Int,LInt>;
friend class LowerSolver<false,false,Scal,Int,LInt>;
friend class LowerSolver<true, false,Scal,Int,LInt>;
friend class LowerSolver<false,true, Scal,Int,LInt>;
friend class LowerSolver<true, true, Scal,Int,LInt>;

using VectorContainer_T = Tensor1<Scal,LInt>;

enum struct PermutationMethod_T : Int8
{
    Identity = 0,
    Manual   = 1,
    AMD      = 2,
    Metis    = 3
};

constexpr friend auto to_ct_string( PermutationMethod_T s )
{
    switch(s)
    {
        case PermutationMethod_T::Identity: return "Identity";
        case PermutationMethod_T::Manual:   return "Manual\0\0";
        case PermutationMethod_T::AMD:      return "AMD\0\0\0\0\0";
        case PermutationMethod_T::Metis:    return "Metis\0\0\0";
    }
}

friend std::string ToString( PermutationMethod_T s )
{
    return to_ct_string(s);
}


enum struct SupernodeStrategy_T : Int8
{
    Maximal     = 0,
    Fundamental = 1,
    Amalgamated = 2
};

constexpr friend auto to_ct_string( SupernodeStrategy_T s )
{
    switch(s)
    {
        case SupernodeStrategy_T::Maximal: return "Maximal\0\0\0\0";
        case SupernodeStrategy_T::Fundamental: return "Fundamental";
        case SupernodeStrategy_T::Amalgamated: return "Amalgamated";
    }
}

friend std::string ToString( SupernodeStrategy_T s )
{
    return to_ct_string(s);
}

enum struct FactorizationMethod_T : Int8
{
    Multifrontal = 0,
    LeftLooking  = 1
};

constexpr friend auto to_ct_string( FactorizationMethod_T s )
{
    switch(s)
    {
        case FactorizationMethod_T::Multifrontal: return "Multifrontal";
        case FactorizationMethod_T::LeftLooking:  return "LeftLooking\0";
    }
}

friend std::string ToString( FactorizationMethod_T s )
{
    return to_ct_string(s);
}

struct Settings_T
{
    Int                   thread_count           = 0; // Use as many threads as suggested by permutation or matrix; otherwise, use one thread.
    PermutationMethod_T   permutation_method     = PermutationMethod_T::AMD;
    SupernodeStrategy_T   supernode_strategy     = SupernodeStrategy_T::Fundamental;
    Int                   amalgamation_threshold = 4;
    FactorizationMethod_T factorization_method   = FactorizationMethod_T::Multifrontal;
    Scal                  regularizer            = 0;
    bool                  delay_symbolicQ        = false;
    bool                  delay_valuesQ          = false;
    bool                  delay_numericQ         = false;
};

class NumericalFactorization_T
{
public:
    
    friend class CholeskyDecomposition<Scal,Int,LInt,Parallel>;
    friend class CholeskyDecomposition<Scal,Int,LInt,Sequential>;
    friend class UpperSolver<false,Scal,Int,LInt>;
    friend class UpperSolver<true, Scal,Int,LInt>;
    friend class LowerSolver<false,false,Scal,Int,LInt>;
    friend class LowerSolver<true, false,Scal,Int,LInt>;
    friend class LowerSolver<false,true, Scal,Int,LInt>;
    friend class LowerSolver<true, true, Scal,Int,LInt>;
    friend class CholeskyFactorizer_LeftLooking<Scal,Int,LInt>;
    friend class CholeskyFactorizer_Multifrontal<Scal,Int,LInt>;
    
private:
    
    Tensor1<Scal,LInt> tri_val;
    Tensor1<Scal,LInt> rec_val;

    bool factorizedQ = false;
    bool goodQ       = false;
    
public:
    
    NumericalFactorization_T() = default;
    
    NumericalFactorization_T(
        const LInt tri_size, const LInt rec_size
    )
    :   tri_val ( tri_size )
    ,   rec_val ( rec_size )
    {}
    
    bool NumericallyFactorizedQ() const
    {
        return factorizedQ;
    }
    
    bool NumericallyGoodQ() const
    {
        return goodQ;
    }
    
    LInt TriangularValueSize() const
    {
        return tri_val.Size();
    }
    
    LInt RectangularValueSize() const
    {
        return rec_val.Size();
    }
    
    friend void swap(
        NumericalFactorization_T && A_,
        NumericalFactorization_T && B_
    ) noexcept
    {
        swap( A_.tri_val,       B_.tri_val      );
        swap( A_.rec_val,       B_.rec_val      );
        swap( A_.factorizedQ,   B_.factorizedQ  );
        swap( A_.goodQ,         B_.goodQ        );
    }
    
    Size_T AllocatedByteCount() const
    {
        return sizeof(Scal) * ToSize_T(tri_val.Size() + rec_val.Size());
    }
    
}; // class NumericalFactorization_T
