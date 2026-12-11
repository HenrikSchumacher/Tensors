class Numeric
{
private:
    
    void * ptr  = nullptr;
    int status  = - 1;
    bool readyQ = false;
    
public:
    
    Numeric() = default;
    
    Numeric( mref<Symbolic> symbolic, cptr<Int> Ap, cptr<Ai> Ai, cptr<Scal> values )
    {
        if( !symbolic.ReadyQ() )
        {
            Msgr::eprint("Numeric", "Called with uninitialized symbolic factorization. symbolic_status. Returning invalid numeric factorization.")
            );
        }
        
        if( symbolic.Status() != UMFPACK_OK )
        {
            Msgr::eprint("Numeric", "Called with invalid symbolic factorization. symbolic_status = ", symbolic.Status(), ". Message: ", Symbolic::ErrorMessage(symbolic), " Returning invalid numeric factorization."
            );
        }
        
        Real * Ax = reinterpret_cast<Real *>(values);

        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_dl_numeric(Ap,Ai,Ax,symbolic.ptr,&ptr,null,null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zl_numeric(Ap,Ai,Ax,null,symbolic.ptr,&ptr,null,null);
            }
        }
        else //  if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                status = umfpack_di_numeric(Ap,Ai,Ax,symbolic.ptr,&ptr,null,null);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                status = umfpack_zi_numeric(Ap,Ai,Ax,null,symbolic.ptr,&ptr,null,null);
            }
        }
        
        if( status != UMFPACK_OK )
        {
            Msgr::eprint("Numeric", "Returned error code is ", status, ". Message: ", Numeric::ErrorMessage(status), " Returning invalid numeric factorization." );
            readyQ = false;
            return;
        }
        
        readyQ = true;
    }
    
    ~Numeric()
    {
        if( ptr == nullptr ) { return; }
        
        if constexpr( SameQ<Int,Int64> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_dl_free_numeric(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zl_free_numeric(&ptr);
            }
        }
        else // if constexpr( SameQ<Int,Int32> )
        {
            if constexpr( SameQ<Scal,Real64> )
            {
                umfpack_di_free_numeric(&ptr);
            }
            else if constexpr( SameQ<Scal,Complex64> )
            {
                umfpack_zi_free_numeric(&ptr);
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
                return "Numeric factorization was successful.";
            }
            case UMFPACK_WARNING_singular_matrix:
            {
                return "Numeric factorization was successful, but the matrix is singular.";
            }
            case UMFPACK_ERROR_out_of_memory:
            {
                return "Insufficient memory to complete the numeric factorization.";
            }
            case UMFPACK_ERROR_argument_missing:
            {
                return "One or more required arguments are missing.";
            }
            case UMFPACK_ERROR_invalid_Symbolic_object:
            {
                return "Symbolic object provided as input is invalid.";
            }
            case UMFPACK_ERROR_different_pattern:
            {
                return "The sparsity pattern has changed since the call to `SymbolicFactorization`.";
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
        return ct_string("UMFPACK<") + TypeName<Scal> + ">Numeric";
    }
};
