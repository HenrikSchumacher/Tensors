#pragma once

namespace Tensors
{
    template<typename T_, IntQ Int_>
    class RaggedList final
    {
    public:
        
        using T   = T_;
        using Int = Int_;
        
        using Class_T = RaggedList;
        
        friend class StringList<Int>;

        RaggedList(
            const IntQ auto expected_sublist_count,
            const IntQ auto expected_element_count
        )
        :   ptrs     { int_cast<Int>(expected_sublist_count) + Int{1} }
        ,   elements { int_cast<Int>(expected_element_count) }
        {
            ptrs.Push(Int{0});
        }
        
        // Default constructor
        RaggedList()
        :   ptrs{ Int{1} }
        {
            ptrs.Push(Int{0});
        }
        
        ~RaggedList() = default;
        
        class Sublist_T
        {
            
        private:
            
            const T * sublist_begin = nullptr;
            const T * sublist_end   = nullptr;
            
        public:
            
            Sublist_T( const T * begin_, const T * end_ )
            :   sublist_begin ( begin_ )
            ,   sublist_end   ( end_ )
            {}
//            mptr<T> begin()
//            {
//                return sublist_begin;
//            }
            
            cptr<T> begin() const
            {
                return sublist_begin;
            }
            
//            mptr<T> end()
//            {
//                return sublist_end;
//            }
            
            cptr<T> end() const
            {
                return sublist_end;
            }
            
            Int Size() const
            {
                return std::distance( sublist_begin, sublist_end );
            }
            
            template<typename S>
            void Write( mptr<S> target ) const
            {
                if( sublist_begin == nullptr || sublist_end == nullptr )
                {
                    Msgr::eprint("Write", "Sublist is invalid. Doing nothing.");
                    return;
                }
                
                if constexpr ( SameQ<T,S> )
                {
                    std::copy( sublist_begin, sublist_end, target );
                }
                else
                {
                    std::transform( sublist_begin, sublist_end, target, static_caster<T,S>() );
                }
            }
            
            template<typename S>
            void Read( mptr<S> target )
            {
                if( sublist_begin == nullptr || sublist_end == nullptr )
                {
                    Msgr::eprint("Write", "Sublist is invalid. Doing nothing.");
                    return;
                }
                
                if constexpr ( SameQ<T,S> )
                {
                    std::copy( target, &target[Size()], sublist_begin );
                }
                else
                {
                    std::transform( target, &target[Size()], sublist_begin, static_caster<S,T>() );
                }
            }
            
//            mref<T> operator[]( Int i )
//            {
//                return sublist_begin[i];
//            }

            cref<T> operator[]( Int i ) const
            {
                return sublist_begin[i];
            }
            
            friend std::string ToString( cref<Sublist_T> s )
            {
                return OutString::FromVector( s.begin(), s.Size() );
            }
            
            static consteval auto ClassName()
            {
                return ct_string("RaggedList")
                    + "<" + TypeName<T>
                    + "," + TypeName<Int>
                    + ">::Sublist_T";
            }
        };
        
    private:
        
        Aggregator<Int,Int> ptrs;
        Aggregator<T  ,Int> elements;
        
    public:
        
//        /*!@brief Messing around with this can be dangerous. Do this only if you know what you are doing.*/
//        mref<Aggregator<Int,Int>> Pointers()
//        {
//            return ptrs;
//        }
        
        /*!@brief Return the list of pointers.*/
        cref<Aggregator<Int,Int>> Pointers() const
        {
            return ptrs;
        }
        
//        /*!@brief Messing around with this can be dangerous. Do this only if you know what you are doing.*/
//        mref<Aggregator<T,Int>> Elements()
//        {
//            return elements;
//        }
        
        /*!@brief Return the list of all stored elements.*/
        cref<Aggregator<T,Int>> Elements() const
        {
            return elements;
        }
        
        /*!@brief Declare that the current sublist ends after the currently last element in `elements`.*/
        void FinishSublist()
        {
            ptrs.Push(elements.Size());
        }
        
        /*!@brief Push `x` to the list of stored elements.*/
        void Push( cref<T> x )
        {
            elements.Push(x);
        }
        
        /*!@brief Push `x` to the list of stored elements.*/
        void Push( T && x )
        {
            elements.Push(std::move(x));
        }
        
        /*!@brief Convert `x` to type `T`, then push it to the list of stored elements.*/
        template<typename S>
        void ConvertPush( cref<S> x )
        {
            elements.ConvertPush(x);
        }
        
        /*!@brief Push the `n` front elements of `x` to the list of stored elements.*/
        void Push( cptr<T> x, const Int n )
        {
            elements.Push(x,n);
        }
        
        /*!@brief Convert the `n` front elements of `x` to type `T`, then push them to the list of stored elements.*/
        template<typename S>
        void ConvertPush( cptr<S> x, const Int n )
        {
            elements.ConvertPush(x,n);
        }
        
        /*!@brief Return the number of sublists.*/
        Int SublistCount() const
        {
            return ptrs.Size() - Int{1};
        }
        
        /*!@brief Return the number of stored elements.*/
        Int ElementCount() const
        {
            return elements.Size();
        }
        
        /*!@brief Return the number of elements in the `i`-th sublist.*/
        Int SublistSize( const Int i ) const
        {
            if( (Int{0} <= i) && (i < SublistCount() ) )
            {
                return ptrs[i+Int(1)] - ptrs[i];
            }
            else if ( i == SublistCount() )
            {
                return elements.Size() - ptrs[i];
            }
            else
            {
                return Int{0};
            }
        }
        
        /*!@brief Return the `i`-th sublist.*/
        Sublist_T Sublist( const Int i ) const
        {
            if( (Int{0} <= i) && (i < SublistCount() ) )
            {
                return Sublist_T( { &elements[ptrs[i]], &elements[ptrs[i+Int(1)]] } );
            }
            else if ( i == SublistCount() )
            {
                return Sublist_T( { &elements[ptrs[i]], &elements[elements.Size()] } );
            }
            else
            {
                return Sublist_T( { &elements[0], &elements[0] } );
            }
        }
        
        /*!@brief Return maximum length of the sublists.*/
        Int MaxSublistSize() const
        {
            Int max = 0;
            
            for( Int i = 0; i < SublistCount(); ++i )
            {
                max = Max(max,ptrs[i+Int(1)] - ptrs[i]);
            }
            
            return max;
        }
        
        /*!@brief Return `i`-th sublist.*/
        Sublist_T operator[]( const Int i ) const
        {
            return Sublist(i);
        }
        
        /*!@brief Return `i`-th sublist.*/
        std::pair<Tensor1<Int,Int>,Tensor1<T,Int>> Disband()
        {
            return std::pair{ ptrs.Disband(), elements.Disband() };
        }
        
    public:
        
        /*!@brief Return the number of allocated bytes.*/
        Size_T AllocatedByteCount() const
        {
            Size_T byte_count = 0;
            
            byte_count += ptrs.AllocatedByteCount();
            byte_count += elements.AllocatedByteCount();
            
            return byte_count;
        }
        
        /*!@brief Convert a human readable string representation.*/
        friend std::string ToString(
            cref<RaggedList> list,
            std::string_view line_prefix = ""
        )
        {
            // TODO: This can be done more efficiently with OutString.
            
            OutString str;
            str.PutChars(line_prefix);
            str.PutChars("{\n");

            {
                const Int s = 0;
                str.PutChars(line_prefix);
                str.PutChar('\t');
                str.PutVector(s.begin(), s.Size());
            }
            
            const Int s_count = list.SublistCount();
            
            for( Int s = 1; s < s_count; ++s )
            {
                str.PutChars(",\n");
                str.PutChars(line_prefix);
                str.PutChar('\t');
                str.PutVector(s.begin(), s.Size());
            }
            
            str.PutChar('\n');
            str.PutChars(line_prefix);
            str.PutChars("}\n");
            
            return str;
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
            return ct_string("RaggedList")
                + "<" + TypeName<T>
                + "," + TypeName<Int>
                + ">";
        }
        
    }; // class RaggedList
    
    
#ifdef LTEMPLATE_H
        
    template<
        typename T, IntQ Int,
        class = typename std::enable_if_t<mma::HasTypeQ<T>>
    >
    inline mma::TensorRef<mma::Type<T>> to_MTensorRef(
        const typename RaggedList<T,Int>::Sublist & sublist
    )
    {
        mint d = sublist.Size();
        auto A = mma::makeTensor<mma::Type<T>>( mint(1), &d );
        sublist.Write( A.data() );
        
        return A;
    }
    
    template<
        typename S, IntQ Int,
        class = typename std::enable_if_t<mma::HasTypeQ<S>>
    >
    inline mma::TensorRef<mma::Type<S>> to_MTensorRef(
        const RaggedList<S,Int> & a
    )
    {
        using T = mma::Type<S>;
        
        mint L = a.SublistCount();
        mint d = mint(2) + L + a.ElementCount();
        auto A = mma::makeTensor<T>( mint(1), &d );
        A.data()[0] = static_cast<T>(L);
        
        a.Pointers().Write( &A.data()[mint(1)] );
        a.Elements().Write( &A.data()[L+mint(2)] );
        
        return A;
    }
    
#endif
    
} // namespace Tensors
