class Symbolic
{
public:
    
    friend class Numeric;
    
private:
    
    void * ptr  = nullptr;
    int  status = - 1;
    bool readyQ = false;
    
public:
    
    Symbolic() = default;
    
    Symbolic( const Int m, cont Int m, cptr<Int> Ap, cptr<Int> Ai )
    {
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_dl_symbolic(m,n,Ap,Ai,null,&ptr,null,null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zl_symbolic(m,n,Ap,Ai,null,null,&ptr,null,null);
            }
        }
        else if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_di_symbolic(m,n,Ap,Ai,null,&ptr,null,null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zi_symbolic(m,n,Ap,Ai,null,null,&ptr,null,null);
            }
        }
        
        if( status != UMFPACK_OK )
        {
            Msgr::eprint("Symbolic", "Returned error code is ", status, ". Message: ", ErrorMessage(status));
            readyQ = false;
            return;
        }
        
        ready = true;
    }
    
    ~Symbolic()
    {
        if( ptr == nullptr ) { return; }
        
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_dl_free_symbolic(&symbolic);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zl_free_symbolic(&ptr);
            }
        }
        else // if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_di_free_symbolic(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zi_free_symbolic(&ptr);
            }
        }
            
        ptr = nullptr;
    }
    
    
    bool ReadyQ() const
    {
        return readyQ;
    }
    
    static std::string ErrorMessage( int status_ )
    {
        switch(status_)
        {
            case UMFPACK_OK:
            {
                return "Symbolic factorization was successful.";
            }
            case UMFPACK_ERROR_n_nonpositive:
            {
                return "Size of matrix is less than zero.";
            }
            case UMFPACK_ERROR_invalid_matrix:
            {
                return "One of the following issues: number of entries in the matrix is negative, first row pointer is nonzero, a column has a negative number of entries, a row index is out of bounds, or the columns of input matrix were jumbled (unsorted columns or duplicate entries).";
            }
            case UMFPACK_ERROR_out_of_memory:
            {
                return "Insufficient memory to perform the symbolic analysis.";
            }
            case UMFPACK_ERROR_argument_missing:
            {
                return "One or more required arguments is missing.";
            }
            case UMFPACK_ERROR_internal_error:
            {
                return "Something very serious went wrong. This is a bug. Please contact the author (DrTimothyAldenDavis@gmail.com).";
            }
            default:
            {
                return "Unknown error code.";
            }
        }
    }
    
public:
    
    using Msgr = Tools::Messenger<Class_T>;
            
    template<typename A>
    static consteval auto MethodName( const A & tag )
    {
        return Msgr::MethodName(tag);
    }
    
    static consteval auto ClassName()
    {
        return ct_string("UMFPACK<") + TypeName<Scal> + ">Symbolic";
    }
};
